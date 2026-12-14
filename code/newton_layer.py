"""Newton projection: an output layer that stops a world model from moving the
centre of mass (COM) without ground support.

Internal forces (motors, damping, joint limits) cannot change COM momentum.
Over one step the net contact force implied by a prediction is

    F = m (v_com' - v_com) / dt + m g z_hat

and on flat ground it must lie in the friction cone {F_z >= 0, |F_x| <= mu F_z}.
If it does not, F is projected onto the cone, giving a target COM velocity
change. The predicted joint velocities are then corrected with the smallest
change in the kinetic-energy metric that reaches it (Gauss's least constraint):

    dv = M^-1 J^T (J M^-1 J^T)^-1 d,    J = d com / d q  at the predicted q'

For a floating-base robot m M^-1 J^T is exactly the base-translation direction:
an impulse through the COM translates the whole robot without moving any joint
(checked to 1e-14 on Hopper, HalfCheetah and Walker2d). So the minimal
correction is to add d to the base's linear velocity, which needs no mass
matrix and no linear solve. J(q) comes from a small network fitted to the
simulator, standing in for a robot's known model.
"""
import json
import pathlib
import time

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn

from energy_check import correlated_actions

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def features(q):
    # q = [rootz, rooty, joints...] for the planar MuJoCo robots.
    return torch.cat([q[..., :1], torch.sin(q[..., 1:]), torch.cos(q[..., 1:])], -1)


class Kinematics(nn.Module):
    """Mass matrix M(q) = L L^T and planar COM Jacobian J(q) (rows x and z)."""

    def __init__(self, nv, n_angles, hidden=256):
        super().__init__()
        self.nv = nv
        self.tril = torch.tril_indices(nv, nv)
        inp = 1 + 2 * n_angles
        body = lambda out: nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                         nn.Linear(hidden, out))
        # Moving the base by dx moves the COM by dx, so the base columns of J are
        # exactly the identity; the network only predicts the remaining columns.
        self.m_net, self.j_net = body(self.tril.shape[1]), body(2 * (nv - 2))
        self.register_buffer("m_scale", torch.ones(()))
        self.register_buffer("eye2", torch.eye(2))

    def mass(self, q):
        flat = self.m_net(features(q))
        L = torch.zeros(*q.shape[:-1], self.nv, self.nv, device=q.device)
        L[..., self.tril[0], self.tril[1]] = flat
        diag = torch.nn.functional.softplus(torch.diagonal(L, dim1=-2, dim2=-1)) + 1e-3
        L = L.tril(-1) + torch.diag_embed(diag)
        return (L @ L.transpose(-1, -2)) * self.m_scale

    def jac(self, q):
        rest = self.j_net(features(q)).view(*q.shape[:-1], 2, self.nv - 2)
        return torch.cat([self.eye2.expand(*q.shape[:-1], 2, 2), rest], -1)


class NewtonProjection(nn.Module):
    def __init__(self, kin, mass, mu, g, dt, nq_obs, tol=0.0):
        super().__init__()
        self.kin = kin
        self.mass_total, self.mu, self.g, self.dt, self.nq_obs, self.tol = mass, mu, g, dt, nq_obs, tol
        self.register_buffer("gvec", torch.tensor([0.0, mass * g]))

    def com_vel(self, obs):
        q, v = obs[..., : self.nq_obs], obs[..., self.nq_obs:]
        return (self.kin.jac(q) @ v.unsqueeze(-1)).squeeze(-1)

    def cone_project(self, f):
        """Project 2D forces (x, z) onto {f_z >= 0, |f_x| <= mu f_z}."""
        fx, fz = f[..., 0], f[..., 1]
        mu = self.mu
        inside = (fz >= 0) & (fx.abs() <= mu * fz)
        polar = mu * fx.abs() <= -fz
        edge = torch.stack([torch.sign(fx) * mu, torch.ones_like(fz)], -1) / np.hypot(mu, 1.0)
        on_edge = edge * (f * edge).sum(-1, keepdim=True).clamp(min=0)
        out = torch.where(polar.unsqueeze(-1), torch.zeros_like(f), on_edge)
        return torch.where(inside.unsqueeze(-1), f, out)

    def violation(self, obs, nxt):
        """Unsupported COM velocity change, m/s per step."""
        f = self.mass_total * (self.com_vel(nxt) - self.com_vel(obs)) / self.dt + self.gvec
        return (f - self.cone_project(f)).norm(dim=-1) * self.dt / self.mass_total

    def forward(self, obs, nxt):
        m, dt = self.mass_total, self.dt
        f = m * (self.com_vel(nxt) - self.com_vel(obs)) / dt + self.gvec
        f_proj = self.cone_project(f)
        gap = (f - f_proj).norm(dim=-1, keepdim=True)
        # Leave predictions within tolerance alone, and shrink the correction by the tolerance otherwise.
        keep = (gap * dt / m - self.tol).clamp(min=0) / (gap * dt / m).clamp(min=1e-9)
        d = (f_proj - f) * keep * dt / m
        # Base linear velocity (x, z) sits at the start of the velocity block.
        shift = torch.zeros_like(nxt)
        shift[..., self.nq_obs:self.nq_obs + 2] = d
        return nxt + shift


def sample_q(env, n, rng):
    model = env.unwrapped.model
    qs, length = [], 0
    env.reset()
    for act in correlated_actions(rng, n // 2, model.nu):
        _, _, term, _, _ = env.step(act)
        qs.append(env.unwrapped.data.qpos.copy())
        length += 1
        if term or length >= 1000:
            env.reset()
            length = 0
    lo, hi = model.jnt_range[3:, 0], model.jnt_range[3:, 1]
    for _ in range(n - len(qs)):
        q = np.zeros(model.nq)
        q[1] = rng.uniform(-0.6, 1.8)
        q[2] = rng.uniform(-np.pi, np.pi)
        q[3:] = rng.uniform(lo * 1.2, hi * 1.2)
        qs.append(q)
    return np.array(qs)


def label(env, qs):
    model = env.unwrapped.model
    data = mujoco.MjData(model)
    Ms = np.zeros((len(qs), model.nv, model.nv))
    Js = np.zeros((len(qs), 2, model.nv))
    jacp = np.zeros((3, model.nv))
    for i, q in enumerate(qs):
        data.qpos[:] = q
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        mujoco.mj_fullM(model, data, Ms[i])
        mujoco.mj_jacSubtreeCom(model, data, jacp, 1)
        Js[i] = jacp[[0, 2]]
    return Ms, Js


def fit_kinematics(env, n=60000, epochs=60, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = env.unwrapped.model
    qs = sample_q(env, n, rng)
    Ms, Js = label(env, qs)
    q = torch.as_tensor(qs[:, 1:], dtype=torch.float32, device=DEV)
    M = torch.as_tensor(Ms, dtype=torch.float32, device=DEV)
    J = torch.as_tensor(Js, dtype=torch.float32, device=DEV)
    kin = Kinematics(model.nv, model.nq - 2).to(DEV)
    kin.m_scale = M.diagonal(dim1=-2, dim2=-1).mean()
    perm = torch.randperm(n, device=DEV)
    test, train = perm[: n // 10], perm[n // 10:]
    opt = torch.optim.Adam(kin.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for _ in range(0, len(train), 512):
            j = train[torch.randint(len(train), (512,), device=DEV)]
            loss = ((kin.mass(q[j]) - M[j]) ** 2).mean() / kin.m_scale**2 + ((kin.jac(q[j]) - J[j]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        rel = lambda a, b: float((torch.linalg.matrix_norm(a - b) / torch.linalg.matrix_norm(b)).median())
        fit = {"mass_rel_err_median": rel(kin.mass(q[test]), M[test]), "jac_rel_err_median": rel(kin.jac(q[test]), J[test])}
    return kin, fit


def build(env, kin, tol=0.0):
    m = env.unwrapped.model
    return NewtonProjection(kin, float(m.body_subtreemass[1]), float(m.geom_friction[:, 0].max()),
                            -float(m.opt.gravity[2]), env.unwrapped.dt, m.nq - 1, tol).to(DEV)


def true_state_obs(env):
    d = env.unwrapped.data
    return np.concatenate([d.qpos[1:], d.qvel])


def self_test(name, seed=0):
    env = gym.make(name)
    env.reset(seed=seed)
    t0 = time.time()
    kin, fit = fit_kinematics(env, seed=seed)
    fit["fit_seconds"] = round(time.time() - t0)
    rng = np.random.default_rng(seed + 1)
    rows, length = [], 0
    env.reset()
    for act in correlated_actions(rng, 20000, env.action_space.shape[0]):
        o = true_state_obs(env)
        _, _, term, _, _ = env.step(act)
        rows.append((o, true_state_obs(env)))
        length += 1
        if term or length >= 1000:
            env.reset()
            length = 0
    o, n = (torch.as_tensor(np.array(x), dtype=torch.float32, device=DEV) for x in zip(*rows))
    layer = build(env, kin)
    with torch.no_grad():
        viol = layer.violation(o, n)
        layer.tol = float(torch.quantile(viol, 0.999))
        proj = layer(o, n)
        changed = ((proj - n).abs().max(-1).values > 1e-5).float().mean()
        after = layer.violation(o, proj)
    report = {"env": name, "fit": fit, "tolerance_p999": layer.tol,
              "real_violation_median": float(viol.median()), "real_frac_changed": float(changed),
              "real_violation_after_projection_max": float(after.max())}
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    torch.save({"state": kin.state_dict(), "tol": layer.tol}, out / f"kinematics_{name}.pt")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    reports = [self_test(n) for n in ["Hopper-v5", "HalfCheetah-v5"]]
    pathlib.Path("results/newton_layer_selftest.json").write_text(json.dumps(reports, indent=2))
