"""Stage 3a: does the centroidal friction-cone law hold on real transitions?

Motors and joint damping are internal forces, so they cannot change the
centre-of-mass (COM) momentum. Only gravity and ground contact can. On flat
ground the total contact force over a step must lie in the friction cone

    F = m (v_com' - v_com) / dt + m g z_hat,    F_z >= 0,   |F_x| <= mu F_z

We report how far F sits outside that cone, converted to "unsupported" COM
velocity change in m/s per step: the speed gained without ground support.
"""
import json
import pathlib

import gymnasium as gym
import mujoco
import numpy as np

from energy_check import correlated_actions


class CentroidalMeter:
    def __init__(self, env):
        self.model = env.unwrapped.model
        self.data = mujoco.MjData(self.model)
        self.dt = env.unwrapped.dt
        self.mass = float(self.model.body_subtreemass[1])
        self.g = -float(self.model.opt.gravity[2])
        self.mu = float(self.model.geom_friction[:, 0].max())

    def com_vel(self, qpos, qvel):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_subtreeVel(self.model, self.data)
        v = self.data.subtree_linvel[1]
        return np.array([v[0], v[2]])

    def violation(self, v0, v1):
        """Distance of the contact force from the friction cone, as m/s per step."""
        fx, fz = (v1 - v0) / self.dt + np.array([0.0, self.g])
        mu = self.mu
        if fz >= 0 and abs(fx) <= mu * fz:
            return 0.0
        # Polar cone: projection onto the cone is the origin.
        if mu * abs(fx) <= -fz:
            dist = np.hypot(fx, fz)
        else:
            edge = np.array([np.sign(fx) * mu, 1.0]) / np.hypot(mu, 1.0)
            f = np.array([fx, fz])
            dist = np.linalg.norm(f - edge * max(0.0, f @ edge))
        return float(dist * self.dt)


def collect(name, steps, seed):
    env = gym.make(name)
    meter = CentroidalMeter(env)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    d = env.unwrapped.data
    out = []
    for act in correlated_actions(rng, steps, env.action_space.shape[0]):
        v0 = meter.com_vel(d.qpos.copy(), d.qvel.copy())
        _, _, term, _, _ = env.step(act)
        v1 = meter.com_vel(d.qpos.copy(), d.qvel.copy())
        out.append((meter.violation(v0, v1), abs(v1[0] - v0[0])))
        if term:
            env.reset()
    return np.array(out), meter


if __name__ == "__main__":
    results = {}
    for name in ["HalfCheetah-v5", "Hopper-v5", "Walker2d-v5"]:
        rows, meter = collect(name, 20000, 0)
        viol, dvx = rows.T
        results[name] = {
            "mu": meter.mu, "mass": meter.mass,
            "frac_violating": float(np.mean(viol > 1e-6)),
            "violation_p99_mps": float(np.percentile(viol, 99)),
            "violation_p999_mps": float(np.percentile(viol, 99.9)),
            "median_abs_dvx_mps": float(np.median(dvx)),
            "p99_abs_dvx_mps": float(np.percentile(dvx, 99)),
        }
        print(name, json.dumps(results[name], indent=2), flush=True)
    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/stage3a_momentum_check.json").write_text(json.dumps(results, indent=2))
