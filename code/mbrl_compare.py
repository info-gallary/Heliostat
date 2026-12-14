"""Stage 4: does the Newton projection layer improve model-based RL?

Methods, all with the same CEM-MPC planner and the same 5-member ensemble:
  single        plan through member 0 only
  newton        member 0 with the Newton projection after every imagined step
  pets          each member propagates its own trajectory, returns averaged
  pets_newton   pets with the projection applied to every member
  newton_train  newton, with every member trained through the projection
  l3            member 0 with the L3 contact layer (robot_torch.py) after every imagined step
  l3_critic     CEM scores with member 0 raw; the top 80 are re-scored through the L3 layer
  l3_agree      as l3_critic, but each of the 80 gets min(raw return, layer return) (stage 14)
  pets_min      pets, but each plan is scored by the minimum of the members' returns (stage 15)
  l3m12_agree   l3_agree with the layer built from a robot model whose link masses and inertias are x1.2
  l3mr_agree    l3_agree with each link's mass and inertia scaled by its own factor in [0.7, 1.3] (stage 16)
  pets_l3_agree pets_min's score for all 400; the top 80 get min(that, min over members with the layer) (stage 17)
  twin_agree    l3_agree with a second learned model (member 1) in the layer's place (stage 19 control); in its logs
                the "l3" fields refer to that second model
  l3q           l3, and positions also come from the robot physics with the same impulses
  ss            semi-structured model (Levy et al. 2024 style): known free robot dynamics + learned residual
  ss_l3         ss with the L3 contact layer after every imagined step
Each method collects its own data from scratch. We log real reward, model
overestimation of planned returns and wall-clock time.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from energy_check import correlated_actions
from exploit_test import DEV, Ensemble, train
from exploit_test2 import Task, collect_random
from newton_layer import Kinematics, build
from robot_torch import ContactLayer, Graphed, PlanarRobot

METHODS = ["single", "newton", "pets", "pets_newton"]
# L3 layer settings, fixed in RESEARCH_NOTES.md (stage 5b) from real transitions only.
L3_CONFIG = {"Hopper-v5": dict(k_contacts=4, slots=(0,)), "HalfCheetah-v5": dict(k_contacts=6, slots=(0, 2, 4))}


class FreePath:
    """Contact-free motion of the robot over one control step, from its model file. This is
    the physics prior of the semi-structured (ss) world model."""

    def __init__(self, env, rk4=False):
        u = env.unwrapped
        if u.model.jnt_type[0] == 0:  # mjJNT_FREE: floating-base 3D robot, integrated as MuJoCo does
            from robot3d import SpatialRobot
            self.robot = SpatialRobot(u.model, DEV)
        else:
            self.robot = PlanarRobot(u.model, DEV, rk4=rk4)
        self.s = self.robot.skip
        self.fs, self.h, self.k = u.frame_skip, float(u.model.opt.timestep), u.model.nq - self.s

    @torch.no_grad()
    def __call__(self, obs, act):
        q = torch.cat([torch.zeros_like(obs[..., :self.s]), obs[..., :self.k]], -1)
        v, a = obs[..., self.k:], act.clamp(-1, 1)
        for _ in range(self.fs):
            q, v, _, _ = self.robot.free_step(q, v, a, self.h)
        return torch.cat([q[..., self.s:], v], -1)


class ResidualEnsemble(Ensemble):
    """Semi-structured world model in the style of Levy et al. (2024): known contact-free robot
    dynamics plus a learned, unconstrained residual for everything the robot model leaves out
    (contact, unmodelled forces). Same networks and training as the black-box ensemble."""

    def __init__(self, n, obs_dim, act_dim, prior):
        super().__init__(n, obs_dim, act_dim)
        self.prior = prior

    def step(self, obs, act, member):
        x = (torch.cat([obs, act], -1) - self.xm) / self.xs
        return self.prior(obs, act) + self.members[member](x) * self.ds + self.dm


def l3_config(env_name):
    """Stage 5b settings, or for a new robot the setting calibrate_l3.py chose by the stage 5c rule."""
    if env_name in L3_CONFIG:
        return L3_CONFIG[env_name]
    chosen = json.loads(pathlib.Path(f"results/l3_calibration_{env_name}.json").read_text())["chosen"]
    return dict(k_contacts=chosen["K"], slots=tuple(chosen["slots"]), rk4=bool(chosen.get("rk4", False)),
                limit_end=bool(chosen.get("limit_end", False)), fista_iters=int(chosen.get("fista_iters", 50)),
                limit_margin=float(chosen.get("limit_margin", 0.05)), slot_config=chosen.get("slot_config", False),
                margin=float(chosen.get("margin", 0.03)), normalise=bool(chosen.get("normalise", False)))


class Imagination:
    """Batched imagined rollouts for one method."""

    def __init__(self, task, model, method, layer):
        self.task, self.model = task, model
        self.members = list(range(len(model.members))) if method.startswith("pets") else [0]
        self.layer = layer if ("newton" in method or "l3" in method) else None
        self.needs_action = "l3" in method
        self.critic = method.endswith("_critic")  # raw model plans, the layer re-scores (stage 5b fallback)
        self.agree = method.endswith("_agree")  # stage 14: re-score with min(raw, layer)
        # stage 15: min over members instead of the mean; stage 17 uses the same score, raw and with the layer
        self.pessimistic = method in ("pets_min", "pets_l3_agree")
        self.second = [1] if method == "twin_agree" else None  # stage 19: second opinion is member 1, no layer

    @torch.no_grad()
    def returns(self, obs, acts, project=True):
        """obs: (dim,), acts: (pop, H, act_dim) -> mean predicted return over members, (pop,).
        project=False skips the layer (used by the critic variant's first pass)."""
        pop, horizon, _ = acts.shape
        members = self.second if (project and self.second) else self.members
        k = len(members)
        o = torch.as_tensor(obs, dtype=torch.float32, device=DEV).expand(k, pop, -1)
        ret = torch.zeros(k, pop, device=DEV)
        alive = torch.ones(k, pop, dtype=torch.bool, device=DEV)
        for t in range(horizon):
            a = acts[:, t]
            nxt = torch.stack([self.model.step(o[i], a, m) for i, m in enumerate(members)])
            if self.layer is not None and project:
                nxt = self.layer(o, a.expand(k, -1, -1), nxt) if self.needs_action else self.layer(o, nxt)
            ret += self.task.reward(nxt, a) * alive
            alive &= self.task.healthy(nxt)
            o = nxt
        return ret.min(0).values if self.pessimistic else ret.mean(0)


def train_through(model, layer, obs, act, nxt, epochs, rng):
    """As exploit_test.train, but the loss is taken after the projection layer."""
    x = torch.as_tensor(np.concatenate([obs, act], 1), dtype=torch.float32, device=DEV)
    o = torch.as_tensor(obs, dtype=torch.float32, device=DEV)
    n1 = torch.as_tensor(nxt, dtype=torch.float32, device=DEV)
    d = n1 - o
    model.xm, model.xs = x.mean(0), x.std(0) + 1e-6
    model.dm, model.ds = d.mean(0), d.std(0) + 1e-6
    xn = (x - model.xm) / model.xs
    n = len(x)
    for m in model.members:
        boot = torch.as_tensor(rng.integers(0, n, n), device=DEV)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
        for _ in range(epochs):
            perm = boot[torch.randperm(n, device=DEV)]
            for b in range(0, n, 256):
                j = perm[b:b + 256]
                pred = layer(o[j], o[j] + m(xn[j]) * model.ds + model.dm)
                loss = (((pred - n1[j]) / model.ds) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()


@torch.no_grad()
def cem(imag, obs, horizon, act_dim, pop=400, elites=40, iters=5, init=None, rescore=80):
    mean = torch.zeros(horizon, act_dim, device=DEV) if init is None else init.clone()
    std = torch.full_like(mean, 0.5)
    for _ in range(iters):
        acts = (mean + std * torch.randn(pop, horizon, act_dim, device=DEV)).clamp(-1, 1)
        if imag.agree:  # stage 14: raw top `rescore`, each scored by min(raw return, layer return)
            raw = imag.returns(obs, acts, project=False)
            idx = raw.topk(rescore).indices
            acts = acts[idx]
            top = acts[torch.minimum(raw[idx], imag.returns(obs, acts)).topk(elites).indices]
        else:
            if imag.critic:  # score all with the raw model, re-score the best `rescore` through the layer
                acts = acts[imag.returns(obs, acts, project=False).topk(rescore).indices]
            top = acts[imag.returns(obs, acts).topk(elites).indices]
        mean, std = top.mean(0), top.std(0) + 1e-3
    return mean


def wrong_model_env(env_name, method, seed):
    """Stage 16: a separate copy of the robot whose link masses and inertias are wrong, used only to build the
    layer. The simulated world (task.env) is unchanged."""
    import gymnasium as gym
    import mujoco
    env = gym.make(env_name)
    m = env.unwrapped.model
    if method.startswith("l3m12"):
        f = np.full(m.nbody - 1, 1.2)
    else:  # l3mr: one factor per link, drawn once per run from its own generator
        f = np.random.default_rng(1000 + seed).uniform(0.7, 1.3, m.nbody - 1)
    m.body_mass[1:] *= f
    m.body_inertia[1:] *= f[:, None]
    mujoco.mj_setConst(m, env.unwrapped.data)
    return env


def run(env_name, method, seed, iters, steps, horizon, warmup, out_dir="results/stage4"):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    task = Task(env_name)
    task.env.reset(seed=seed)
    m = task.u.model
    kin = Kinematics(m.nv, m.nq - 2).to(DEV)  # always built, so the torch RNG stream is the same for every method
    layer = None
    ckpt_path = pathlib.Path(f"results/kinematics_{env_name}.pt")
    if ckpt_path.exists():  # the Newton layer needs a calibrated checkpoint (none for Walker2d)
        ckpt = torch.load(ckpt_path, map_location=DEV)
        kin.load_state_dict(ckpt["state"])
        layer = build(task.env, kin, tol=ckpt["tol"])
    if "l3" in method:
        lenv = wrong_model_env(env_name, method, seed) if method.startswith(("l3m12", "l3mr")) else task.env
        layer = Graphed(ContactLayer(lenv, project_q=method.startswith("l3q"),
                                     **{"fista_iters": 50, **l3_config(env_name)}))
    free = FreePath(task.env, rk4=l3_config(env_name).get("rk4", False)) if method.startswith("ss") else None
    if free is not None:
        model = ResidualEnsemble(5, task.obs_dim, task.act_dim, Graphed(free)).to(DEV)
    else:
        model = Ensemble(5, task.obs_dim, task.act_dim).to(DEV)
    data = collect_random(task, warmup, rng)
    log = []
    t_start = time.time()
    for it in range(iters):
        t0 = time.time()
        obs, act, nxt = map(np.array, zip(*data))
        if method == "newton_train":
            train_through(model, layer, obs, act, nxt, epochs=40, rng=rng)
        elif free is not None:  # residual target nxt - free(obs, act), via train's nxt - obs
            t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=DEV)
            f = torch.cat([free(t(obs[i:i + 4096]), t(act[i:i + 4096])) for i in range(0, len(obs), 4096)])
            train(model, obs, act, nxt - f.cpu().numpy().astype(np.float64) + obs, epochs=40, rng=rng)
        else:
            train(model, obs, act, nxt, epochs=40, rng=rng)
        imag = Imagination(task, model, method, layer)
        o, plan, length = task.reset(), None, 0
        rewards, falls, overs = [], 0, []
        overs_raw, overs_l3 = [], []  # stage 14 only: the chosen plan's raw and layer errors
        for step in range(steps):
            state = task.state()
            plan = cem(imag, o, horizon, task.act_dim, init=None if plan is None else torch.cat([plan[1:], plan[-1:]]))
            # Every 25 steps, compare the plan's predicted return with what it earns in reality.
            if step % 25 == 0:
                pred = float(imag.returns(o, plan[None])[0])
                if imag.agree:  # the planner's score is min(raw, layer); keep both for the mechanism check
                    p_raw, p_l3 = float(imag.returns(o, plan[None], project=False)[0]), pred
                    pred = min(p_raw, p_l3)
                real, oo = 0.0, task.set_state(state)
                for a in plan.cpu().numpy().astype(np.float64):
                    oo, done = task.step(a)
                    real += float(task.reward(torch.as_tensor(oo), torch.as_tensor(a)))
                    if done:
                        break
                overs.append(pred - real)
                if imag.agree:
                    overs_raw.append(p_raw - real)
                    overs_l3.append(p_l3 - real)
                o = task.set_state(state)
            act_np = plan[0].cpu().numpy().astype(np.float64)
            o1, done = task.step(act_np)
            r = float(task.reward(torch.as_tensor(o1), torch.as_tensor(act_np)))
            rewards.append(r)
            data.append((o, act_np, o1))
            o, length = o1, length + 1
            if done or length >= 1000:
                falls += int(done)
                o, plan, length = task.reset(), None, 0
        log.append({"iter": it, "reward_per_step": float(np.mean(rewards)), "falls": falls,
                    "overestimate_mean": float(np.mean(overs)), "seconds": round(time.time() - t0)})
        if imag.agree:
            log[-1].update(over_raw_mean=float(np.mean(overs_raw)), over_l3_mean=float(np.mean(overs_l3)),
                           gain_pos_share=float(np.mean(np.array(overs_l3) > np.array(overs_raw))))
        print(f"{env_name} {method} seed {seed} iter {it}: {log[-1]}", flush=True)
    result = {"env": env_name, "method": method, "seed": seed, "log": log,
              "total_seconds": round(time.time() - t_start)}
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{env_name}_{method}_seed{seed}.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=["Hopper-v5", "HalfCheetah-v5"])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--seeds", type=int, nargs="+", default=[10])
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--warmup", type=int, default=10000)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--out", default="results/stage4", help="result folder (stage 18: results/stage18)")
    a = p.parse_args()
    torch.set_num_threads(4)
    for env_name in a.envs:
        for seed in a.seeds:
            for method in a.methods:
                if a.skip_existing and pathlib.Path(f"{a.out}/{env_name}_{method}_seed{seed}.json").exists():
                    continue
                run(env_name, method, seed, a.iters, a.steps, a.horizon, a.warmup, a.out)
