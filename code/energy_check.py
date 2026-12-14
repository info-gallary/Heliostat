"""Stage 1: does the energy inequality hold on real simulator transitions?

For each environment step we compare the change in mechanical energy with the
work done by the actuators. Friction, damping and contact should only remove
energy, so  dE - W  should be at or below zero, up to contact and integration
error. Positive values mean energy was created.

W_exact sums actuator power over physics substeps. W_est uses only the two end
points of the step, which is all that is available for a learned model.
"""
import argparse
import json
import pathlib

import gymnasium as gym
import mujoco
import numpy as np


class EnergyMeter:
    """Evaluates mechanical energy and estimated work from observations."""

    def __init__(self, env):
        self.model = env.unwrapped.model
        self.data = mujoco.MjData(self.model)
        self.model.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        self.nq, self.nv = self.model.nq, self.model.nv
        self.dt = env.unwrapped.dt
        self.gear = self.model.actuator_gear[:, 0].copy()
        joint = self.model.actuator_trnid[:, 0]
        self.dof = self.model.jnt_dofadr[joint].copy()
        self.skip_x = self.nq - (env.observation_space.shape[0] - self.nv)

    def state(self, obs):
        qpos = np.zeros(self.nq)
        qpos[self.skip_x:] = obs[: self.nq - self.skip_x]
        return qpos, obs[self.nq - self.skip_x:]

    def energy(self, obs):
        qpos, qvel = self.state(obs)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return float(self.data.energy.sum())

    def work_est(self, obs, act, next_obs):
        _, v0 = self.state(obs)
        _, v1 = self.state(next_obs)
        return float(np.sum(self.gear * act * 0.5 * (v0[self.dof] + v1[self.dof])) * self.dt)


def correlated_actions(rng, n, dim, rho=0.9):
    a = np.zeros(dim)
    for _ in range(n):
        a = rho * a + np.sqrt(1 - rho**2) * rng.normal(size=dim)
        yield np.clip(a, -1, 1)


def collect(name, steps, seed):
    env = gym.make(name, exclude_current_positions_from_observation=True)
    meter = EnergyMeter(env)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    frame_skip = env.unwrapped.frame_skip
    rows = []
    for act in correlated_actions(rng, steps, env.action_space.shape[0]):
        act = act.astype(np.float64)
        data, model = env.unwrapped.data, env.unwrapped.model
        e0 = meter.energy(obs)
        # Step the physics manually so that exact actuator work can be summed.
        w_exact = 0.0
        data.ctrl[:] = act
        for _ in range(frame_skip):
            mujoco.mj_step(model, data)
            w_exact += float(np.dot(data.qfrc_actuator, data.qvel)) * model.opt.timestep
        next_obs = env.unwrapped._get_obs()
        e1 = meter.energy(next_obs)
        rows.append((e1 - e0, w_exact, meter.work_est(obs, act, next_obs)))
        healthy = getattr(env.unwrapped, "is_healthy", True)
        obs = next_obs
        if not healthy:
            obs, _ = env.reset()
    env.close()
    return np.array(rows)


def summarize(rows):
    de, w_exact, w_est = rows.T
    exact, est = de - w_exact, de - w_est
    scale = float(np.median(np.abs(de)))
    q = lambda x, p: float(np.percentile(x, p))
    return {
        "median_abs_dE": scale,
        "exact_frac_positive": float(np.mean(exact > 0)),
        "exact_p99": q(exact, 99),
        "exact_p999": q(exact, 99.9),
        "exact_median": q(exact, 50),
        "est_frac_positive": float(np.mean(est > 0)),
        "est_p99": q(est, 99),
        "est_p999": q(est, 99.9),
        "est_median": q(est, 50),
        "work_est_vs_exact_rmse": float(np.sqrt(np.mean((w_est - w_exact) ** 2))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    results = {}
    for name in ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"]:
        results[name] = summarize(collect(name, args.steps, args.seed))
        print(name, json.dumps(results[name], indent=2))
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    (out / "stage1_energy_check.json").write_text(json.dumps(results, indent=2))
