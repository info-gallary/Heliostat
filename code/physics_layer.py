"""Gauss projection: an output layer that stops a world model from creating energy.

Given a predicted next state (q', v') from any dynamics network, the layer
enforces the discrete dissipation inequality

    E(q', v') - E(q, v) <= W + tol,   W = (dt / 2) tau . (v + v')

where E = 1/2 v^T M(q) v + V(q) and tau are the actuator forces. With q' fixed,
the admissible set of v' is a ball in the kinetic-energy metric M(q'):

    (v' - c)^T M' (v' - c) <= rho,   c = (dt / 2) M'^{-1} tau

so the closest admissible velocity in that metric (least constraint in Gauss's
sense) is a radial pull towards c. The layer is closed form and differentiable.
Known joint damping B can be added (`damping=True`), replacing M' with
M' + dt B for a tighter check.

M(q) and V(q) come from small networks fitted to the simulator's mass matrix and
potential energy, standing in for a robot's known model (e.g. from its URDF).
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


class Mechanics(nn.Module):
    """M(q) as L L^T + eps I and V(q), from HalfCheetah observation layout."""

    def __init__(self, nv, n_angles, hidden=256):
        super().__init__()
        self.nv = nv
        self.tril = torch.tril_indices(nv, nv)
        inp = 1 + 2 * n_angles
        self.m_net = nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                   nn.Linear(hidden, self.tril.shape[1]))
        self.v_net = nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                   nn.Linear(hidden, 1))
        self.register_buffer("v_mean", torch.zeros(()))
        self.register_buffer("v_std", torch.ones(()))
        self.register_buffer("m_scale", torch.ones(()))

    @staticmethod
    def features(q):
        # q = [rootz, rooty, joints...]; angles enter through sin and cos.
        return torch.cat([q[..., :1], torch.sin(q[..., 1:]), torch.cos(q[..., 1:])], -1)

    def mass(self, q):
        flat = self.m_net(self.features(q))
        L = torch.zeros(*q.shape[:-1], self.nv, self.nv, device=q.device)
        L[..., self.tril[0], self.tril[1]] = flat
        diag = torch.nn.functional.softplus(torch.diagonal(L, dim1=-2, dim2=-1)) + 1e-3
        L = L.tril(-1) + torch.diag_embed(diag)
        return (L @ L.transpose(-1, -2)) * self.m_scale

    def potential(self, q):
        return self.v_net(self.features(q)).squeeze(-1) * self.v_std + self.v_mean

    def energy(self, q, v):
        return 0.5 * torch.einsum("...i,...ij,...j->...", v, self.mass(q), v) + self.potential(q)


class GaussProjection(nn.Module):
    def __init__(self, mech, gear, act_dof, dt, nq_obs, damping=None, tol=0.0):
        super().__init__()
        self.mech = mech
        self.dt, self.nq_obs, self.tol = dt, nq_obs, tol
        tau_map = torch.zeros(len(gear), mech.nv)
        tau_map[torch.arange(len(gear)), torch.as_tensor(act_dof)] = torch.as_tensor(gear, dtype=torch.float32)
        self.register_buffer("tau_map", tau_map)
        self.register_buffer("damp", torch.zeros(mech.nv) if damping is None else torch.as_tensor(damping, dtype=torch.float32))

    def split(self, obs):
        return obs[..., : self.nq_obs], obs[..., self.nq_obs:]

    def residual(self, obs, act, nxt):
        """Energy created beyond actuator work (and damping, if set). Positive means created."""
        q, v = self.split(obs)
        q1, v1 = self.split(nxt)
        tau = act @ self.tau_map
        work = 0.5 * self.dt * (tau * (v + v1)).sum(-1)
        loss = 0.5 * self.dt * (self.damp * (v**2 + v1**2)).sum(-1)
        return self.mech.energy(q1, v1) - self.mech.energy(q, v) - work + loss

    def forward(self, obs, act, nxt):
        q, v = self.split(obs)
        q1, v1 = self.split(nxt)
        tau = act @ self.tau_map
        M1 = self.mech.mass(q1) + torch.diag_embed(self.dt * self.damp).expand(*q1.shape[:-1], -1, -1)
        e0 = self.mech.energy(q, v)
        budget = (e0 + 0.5 * self.dt * (tau * v).sum(-1) - 0.5 * self.dt * (self.damp * v**2).sum(-1)
                  - self.mech.potential(q1) + self.tol)
        c = 0.5 * self.dt * torch.linalg.solve(M1, tau.unsqueeze(-1)).squeeze(-1)
        rho = 2 * budget + torch.einsum("...i,...ij,...j->...", c, M1, c)
        d = v1 - c
        dist2 = torch.einsum("...i,...ij,...j->...", d, M1, d)
        scale = torch.sqrt(rho.clamp(min=0) / dist2.clamp(min=1e-9)).clamp(max=1.0)
        v_proj = c + d * scale.unsqueeze(-1)
        return torch.cat([q1, v_proj], -1), scale


def sample_states(env, n, rng):
    """Mix of states visited under random actions and states spread over joint ranges."""
    model = env.unwrapped.model
    qs = []
    obs, _ = env.reset()
    for i, act in enumerate(correlated_actions(rng, n // 2, model.nu)):
        env.step(act)
        qs.append(env.unwrapped.data.qpos.copy())
        if (i + 1) % 1000 == 0:
            env.reset()
    lo, hi = model.jnt_range[3:, 0], model.jnt_range[3:, 1]
    for _ in range(n - len(qs)):
        q = np.zeros(model.nq)
        q[1] = rng.uniform(-0.6, 1.2)
        q[2] = rng.uniform(-np.pi, np.pi)
        q[3:] = rng.uniform(lo * 1.2, hi * 1.2)
        qs.append(q)
    return np.array(qs)


def label(env, qs):
    model = env.unwrapped.model
    model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
    data = mujoco.MjData(model)
    Ms, Vs = np.zeros((len(qs), model.nv, model.nv)), np.zeros(len(qs))
    for i, q in enumerate(qs):
        data.qpos[:] = q
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        mujoco.mj_fullM(model, data, Ms[i])
        Vs[i] = data.energy[0]
    return Ms, Vs


def fit_mechanics(env, n=60000, epochs=60, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = env.unwrapped.model
    qs = sample_states(env, n, rng)
    Ms, Vs = label(env, qs)
    q = torch.as_tensor(qs[:, 1:], dtype=torch.float32, device=DEV)
    M = torch.as_tensor(Ms, dtype=torch.float32, device=DEV)
    V = torch.as_tensor(Vs, dtype=torch.float32, device=DEV)
    mech = Mechanics(model.nv, model.nq - 2).to(DEV)
    mech.v_mean, mech.v_std = V.mean(), V.std()
    mech.m_scale = M.diagonal(dim1=-2, dim2=-1).mean()
    n_test = n // 10
    perm = torch.randperm(n, device=DEV)
    test, train = perm[:n_test], perm[n_test:]
    opt = torch.optim.Adam(mech.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for _ in range(epochs):
        for b in range(0, len(train), 512):
            j = train[torch.randperm(len(train), device=DEV)[:512]]
            loss_m = ((mech.mass(q[j]) - M[j]) ** 2).mean() / mech.m_scale**2
            loss_v = (((mech.potential(q[j]) - V[j]) / mech.v_std) ** 2).mean()
            loss = loss_m + loss_v
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        Mt, Vt = mech.mass(q[test]), mech.potential(q[test])
        rel_m = float((torch.linalg.matrix_norm(Mt - M[test]) / torch.linalg.matrix_norm(M[test])).median())
        v_err = float((Vt - V[test]).abs().median())
        v_r2 = float(1 - ((Vt - V[test]) ** 2).mean() / V[test].var())
    return mech, {"mass_rel_frobenius_err_median": rel_m, "potential_abs_err_median": v_err, "potential_r2": v_r2}


def build(env, mech, tol=0.0, damping=False):
    model = env.unwrapped.model
    joint = model.actuator_trnid[:, 0]
    return GaussProjection(mech, model.actuator_gear[:, 0], model.jnt_dofadr[joint], env.unwrapped.dt,
                           nq_obs=model.nq - 1, damping=model.dof_damping.copy() if damping else None, tol=tol).to(DEV)


def self_test(seed=0):
    """Fit mechanics, calibrate tolerance on real transitions, check the layer."""
    env = gym.make("HalfCheetah-v5")
    env.reset(seed=seed)
    t0 = time.time()
    mech, fit = fit_mechanics(env, seed=seed)
    fit["fit_seconds"] = round(time.time() - t0)
    rng = np.random.default_rng(seed + 1)
    obs, _ = env.reset()
    rows = []
    for i, act in enumerate(correlated_actions(rng, 20000, 6)):
        nxt, *_ = env.step(act)
        rows.append((obs, act, nxt))
        obs = nxt
        if (i + 1) % 1000 == 0:
            obs, _ = env.reset()
    o, a, n = (torch.as_tensor(np.array(x), dtype=torch.float32, device=DEV) for x in zip(*rows))
    report = {"fit": fit}
    for damping in (False, True):
        layer = build(env, mech, damping=damping)
        with torch.no_grad():
            res = layer.residual(o, a, n)
            tol = float(torch.quantile(res, 0.999))
            layer.tol = tol
            proj, scale = layer(o, a, n)
            moved = (scale < 1).float().mean()
            rel_change = ((proj - n).norm(dim=-1) / n.norm(dim=-1)).mean()
        report["balance" if damping else "passivity"] = {
            "tolerance_p999": tol,
            "real_residual_median": float(res.median()),
            "real_frac_positive": float((res > 0).float().mean()),
            "real_frac_projected": float(moved),
            "real_mean_rel_change": float(rel_change),
        }
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    torch.save(mech.state_dict(), out / "mechanics_halfcheetah.pt")
    (out / "physics_layer_selftest.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    self_test()
