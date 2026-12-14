"""Stage 5a kill test: does action-coupled physics capture the exploited return?

Known robot, unknown world. Over one control step,

    v' = v_free(q, v, a) + R lambda

v_free is the robot's motion under action a with contacts and joint limits
switched off. R maps impulses at the start of the step (floor contacts, joint
limits) to the velocity at its end. lambda is the only unknown. A predicted v'
is projected onto the admissible set in the kinetic metric M(q) (Gauss's least
constraint):

    L2  lambda free                         (affine subspace, least squares)
    L3  floor contacts in the friction cone, limit impulses one-sided (NNLS)

All robot quantities come from MuJoCo evaluated at the given (possibly
imagined) state, standing in for a URDF. Hypotheses A1-A3 are fixed in
RESEARCH_NOTES.md.
"""
import argparse
import copy
import json
import pathlib

import mujoco
import numpy as np
import torch
from scipy.optimize import nnls

from energy_check import correlated_actions
from exploit_test import DEV, Ensemble, train
from exploit_test2 import Task, collect_random
from mbrl_compare import Imagination, cem
from newton_layer import Kinematics, build

CONTACT_MARGIN = 0.03
LIMIT_MARGIN = 0.05


class RobotPhysics:
    def __init__(self, env):
        u = env.unwrapped
        self.frame_skip = u.frame_skip
        self.free = copy.deepcopy(u.model)
        self.free.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        self.col = copy.deepcopy(u.model)
        self.col.geom_margin[:] = CONTACT_MARGIN
        self.df, self.dc = mujoco.MjData(self.free), mujoco.MjData(self.col)
        m = self.col
        self.nv, self.mass = m.nv, float(m.body_subtreemass[1])
        self.limited = [(int(m.jnt_dofadr[j]), *m.jnt_range[j]) for j in range(m.njnt) if m.jnt_limited[j]]

    def _set(self, model, data, q_obs, v):
        data.qpos[0] = 0.0
        data.qpos[1:] = q_obs
        data.qvel[:] = v
        mujoco.mj_forward(model, data)

    def _free_end(self, q_obs, v, a):
        self._set(self.free, self.df, q_obs, v)
        self.df.ctrl[:] = a
        mujoco.mj_step(self.free, self.df, nstep=self.frame_skip)
        return self.df.qvel.copy()

    def _free_path(self, q_obs, v, a):
        """Contact-free motion over the control step: state at the start of each substep, and v at the end."""
        self._set(self.free, self.df, q_obs, v)
        self.df.ctrl[:] = a
        path = []
        for _ in range(self.frame_skip):
            path.append((self.df.qpos.copy(), self.df.qvel.copy()))
            mujoco.mj_step(self.free, self.df)
        return path, self.df.qvel.copy()

    def _response(self, path, a, G, v_end):
        """Velocity at the end of the step per unit impulse along each column of G, applied at
        the start of each substep (impulses can land anywhere in the step)."""
        R = []
        M = np.zeros((self.nv, self.nv))
        for j, (qpos, qvel) in enumerate(path):
            self.df.qpos[:], self.df.qvel[:] = qpos, qvel
            mujoco.mj_forward(self.free, self.df)
            mujoco.mj_fullM(self.free, self.df, M)
            Minv = np.linalg.inv(M)
            for i in range(G.shape[1]):
                dv = Minv @ G[:, i]
                eps = 1e-2 / max(np.linalg.norm(dv), 1e-9)
                self.df.qpos[:], self.df.qvel[:] = qpos, qvel + eps * dv
                self.df.ctrl[:] = a
                mujoco.mj_step(self.free, self.df, nstep=self.frame_skip - j)
                R.append((self.df.qvel - v_end) / eps)
        return np.array(R).T.reshape(self.nv, len(path) * G.shape[1])

    def _contacts(self, q_obs):
        """Floor contacts within the margin: (world point, body, mu)."""
        self._set(self.col, self.dc, q_obs, np.zeros(self.nv))
        out = []
        for i in range(self.dc.ncon):
            c = self.dc.contact[i]
            if 0 in (c.geom1, c.geom2) and c.dist < CONTACT_MARGIN:
                g = c.geom2 if c.geom1 == 0 else c.geom1
                body = int(self.col.geom_bodyid[g])
                local = self.dc.xmat[body].reshape(3, 3).T @ (c.pos - self.dc.xpos[body])
                out.append((body, local, float(c.mu)))
        return out

    def constraints(self, q_obs, v, q_next):
        """Impulse directions in generalised coordinates at q, and their cone structure.

        Returns columns G (nv, k) and an edge matrix E (k, n_beta) such that the
        admissible impulses for L3 are G E beta with beta >= 0.
        """
        found = self._contacts(q_obs) + self._contacts(q_next)
        self._set(self.col, self.dc, q_obs, v)
        M = np.zeros((self.nv, self.nv))
        mujoco.mj_fullM(self.col, self.dc, M)
        cols, edges = [], []
        jp = np.zeros((3, self.nv))
        for body, local, mu in found:
            point = self.dc.xpos[body] + self.dc.xmat[body].reshape(3, 3) @ local
            mujoco.mj_jac(self.col, self.dc, jp, None, point, body)
            k = len(cols)
            cols += [jp[0].copy(), jp[2].copy()]  # impulse along x and z
            edges += [(k, k + 1, mu)]
        n_contact_cols = len(cols)
        for dof, lo, hi in self.limited:
            q = q_obs[dof - 1]
            if q < lo + LIMIT_MARGIN or q > hi - LIMIT_MARGIN:
                e = np.zeros(self.nv)
                e[dof] = 1.0 if q < lo + LIMIT_MARGIN else -1.0
                cols.append(e)
        G = np.array(cols).T if cols else np.zeros((self.nv, 0))
        E = np.zeros((G.shape[1], 2 * len(edges) + G.shape[1] - n_contact_cols))
        for i, (kx, kz, mu) in enumerate(edges):
            E[kx, 2 * i], E[kz, 2 * i] = mu, 1.0
            E[kx, 2 * i + 1], E[kz, 2 * i + 1] = -mu, 1.0
        for i in range(G.shape[1] - n_contact_cols):
            E[n_contact_cols + i, 2 * len(edges) + i] = 1.0
        return M, G, E

    def project(self, q_obs, v, a, v_pred, q_next):
        """Returns {level: projected v'} and the unexplained velocity for each level."""
        path, v_free = self._free_path(q_obs, v, a)
        M, G, E = self.constraints(q_obs, v, q_next)
        R = self._response(path, a, G, v_free)
        E = np.kron(np.eye(len(path)), E)  # same cone in every substep
        Lt = np.linalg.cholesky(M).T  # ||x||_M = ||Lt x||
        e = v_pred - v_free
        out = {}
        if G.shape[1]:
            lam = np.linalg.lstsq(Lt @ R, Lt @ e, rcond=None)[0]
            out["L2"] = v_free + R @ lam
            beta, _ = nnls(Lt @ R @ E, Lt @ e)
            out["L3"] = v_free + R @ E @ beta
        else:
            out["L2"] = out["L3"] = v_free
        resid = {k: float(np.linalg.norm(Lt @ (v_pred - x)) / np.sqrt(self.mass)) for k, x in out.items()}
        return out, resid


def real_residuals(task, phys, n, rng):
    rows, o, length = [], task.reset(), 0
    for act in correlated_actions(rng, n, task.act_dim):
        o1, done = task.step(act)
        k = task.nq_obs
        _, r = phys.project(o[:k], o[k:], act, o1[k:], o1[:k])
        rows.append(r)
        o, length = o1, length + 1
        if done or length >= 1000:
            o, length = task.reset(), 0
    return {lvl: np.array([r[lvl] for r in rows]) for lvl in ("L2", "L3")}


@torch.no_grad()
def imagine(task, model, obs, plan, phys=None, level=None, newton=None):
    """Member-0 rollout; projects velocities with `phys` at `level`, or with the Newton layer."""
    k = task.nq_obs
    o = torch.as_tensor(obs, dtype=torch.float32, device=DEV)[None]
    ret, alive, resid = 0.0, True, []
    acts = plan.cpu().numpy().astype(np.float64)
    for t in range(len(plan)):
        a = plan[t:t + 1]
        nxt = model.step(o, a, 0)
        if newton is not None:
            nxt = newton(o, nxt)
        elif phys is not None:
            on, nn = o[0].double().cpu().numpy(), nxt[0].double().cpu().numpy()
            proj, r = phys.project(on[:k], on[k:], acts[t], nn[k:], nn[:k])
            resid.append(r["L3"])
            if level is not None:
                nn[k:] = proj[level]
                nxt = torch.as_tensor(nn, dtype=torch.float32, device=DEV)[None]
        if alive:
            ret += float(task.reward(nxt, a)[0])
        alive = alive and bool(task.healthy(nxt)[0])
        o = nxt
    return ret, resid


def real_return(task, state, plan):
    task.set_state(state)
    ret = 0.0
    for a in plan.cpu().numpy().astype(np.float64):
        o, done = task.step(a)
        ret += float(task.reward(torch.as_tensor(o), torch.as_tensor(a)))
        if done:
            break
    return ret


def run(env_name, seed, steps=150, every=10, horizon=15, warmup=10000, n_real=20000):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    task = Task(env_name)
    task.env.reset(seed=seed)
    phys = RobotPhysics(task.env)
    ckpt = torch.load(f"results/kinematics_{env_name}.pt", map_location=DEV)
    m = task.u.model
    kin = Kinematics(m.nv, m.nq - 2).to(DEV)
    kin.load_state_dict(ckpt["state"])
    newton0 = build(task.env, kin, tol=0.0)
    model = Ensemble(5, task.obs_dim, task.act_dim).to(DEV)
    obs, act, nxt = map(np.array, zip(*collect_random(task, warmup, rng)))
    train(model, obs, act, nxt, epochs=40, rng=rng)
    real = real_residuals(task, phys, n_real, np.random.default_rng(seed + 1000))

    single = Imagination(task, model, "single", None)
    o, plan, probes, imag_resid = task.reset(), None, [], []
    for step in range(steps):
        state = task.state()
        if step % every == 0:
            p = cem(single, o, horizon, task.act_dim)
            r_raw, resid = imagine(task, model, o, p, phys=phys)
            imag_resid += resid
            row = {"R_raw": r_raw, "R_real": real_return(task, state, p),
                   "R_L1": imagine(task, model, o, p, newton=newton0)[0],
                   "R_L2": imagine(task, model, o, p, phys=phys, level="L2")[0],
                   "R_L3": imagine(task, model, o, p, phys=phys, level="L3")[0]}
            probes.append(row)
            o = task.set_state(state)
        plan = cem(single, o, horizon, task.act_dim, init=None if plan is None else torch.cat([plan[1:], plan[-1:]]))
        o, done = task.step(plan[0].cpu().numpy().astype(np.float64))
        if done:
            o, plan = task.reset(), None
    q = lambda x: np.percentile(x, [50, 90, 99, 99.9]).round(5).tolist()
    out = {"env": env_name, "seed": seed, "real_resid_L2_p50_90_99_999": q(real["L2"]),
           "real_resid_L3_p50_90_99_999": q(real["L3"]), "imag_resid_L3_p50_90_99_999": q(imag_resid),
           "probes": probes}
    path = pathlib.Path("results/stage5a")
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{env_name}_seed{seed}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "probes"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=["HalfCheetah-v5", "Hopper-v5"])
    p.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22, 23, 24])
    p.add_argument("--steps", type=int, default=150)
    p.add_argument("--n-real", type=int, default=20000)
    a = p.parse_args()
    torch.set_num_threads(4)
    for env_name in a.envs:
        for seed in a.seeds:
            run(env_name, seed, steps=a.steps, n_real=a.n_real)
