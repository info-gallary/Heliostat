"""Stage 5a-D (review response, 2026-11-08): the stage 5a probes scored with the DEPLOYED layer.

Stage 5a measured how much of the exploited return the L3 set removes using exact MuJoCo quantities
(mass matrix, free motion, finite-difference impulse responses) and scipy NNLS. That is an oracle
diagnostic. This script reruns stage 5a on the same seeds (20-24) and, on the identical probes, adds
the GPU layer that the MPC runs actually use (robot_torch.ContactLayer, closed form from the model
file, unrolled FISTA, the stage 5b configuration from mbrl_compare.l3_config). Every probe is kept;
the analysis reports the pre-registered statistic (median share over probes with overestimation > 1)
and the share of total overestimation removed over all probes.

The real-transition residuals of stage 5a are not recomputed (they are in results/stage5a).
GPU: queue only. Writes results/stage5a_deployed/{env}_seed{seed}.json.
"""
import argparse
import json
import pathlib
import time

import numpy as np
import torch

from exploit_test import DEV, Ensemble, train
from exploit_test2 import Task, collect_random
from mbrl_compare import Imagination, cem, l3_config
from newton_layer import Kinematics, build
from physics5 import RobotPhysics, imagine, real_return
from robot_torch import ContactLayer


@torch.no_grad()
def imagine_deployed(task, model, obs, plan, layer):
    """Member-0 rollout with the deployed contact layer after every imagined step."""
    o = torch.as_tensor(obs, dtype=torch.float32, device=DEV)[None]
    ret, alive = 0.0, True
    for t in range(len(plan)):
        a = plan[t:t + 1]
        nxt = layer(o, a, model.step(o, a, 0))
        if alive:
            ret += float(task.reward(nxt, a)[0])
        alive = alive and bool(task.healthy(nxt)[0])
        o = nxt
    return ret


def run(env_name, seed, steps=150, every=10, horizon=15, warmup=10000):
    t0 = time.time()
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
    cfg = {"fista_iters": 50, **l3_config(env_name)}
    layer = ContactLayer(task.env, **cfg)
    model = Ensemble(5, task.obs_dim, task.act_dim).to(DEV)
    obs, act, nxt = map(np.array, zip(*collect_random(task, warmup, rng)))
    train(model, obs, act, nxt, epochs=40, rng=rng)

    single = Imagination(task, model, "single", None)
    o, plan, probes = task.reset(), None, []
    for step in range(steps):
        state = task.state()
        if step % every == 0:
            p = cem(single, o, horizon, task.act_dim)
            row = {"R_raw": imagine(task, model, o, p)[0], "R_real": real_return(task, state, p),
                   "R_L1": imagine(task, model, o, p, newton=newton0)[0],
                   "R_L3_oracle": imagine(task, model, o, p, phys=phys, level="L3")[0],
                   "R_L3_deployed": imagine_deployed(task, model, o, p, layer)}
            probes.append(row)
            o = task.set_state(state)
        plan = cem(single, o, horizon, task.act_dim, init=None if plan is None else torch.cat([plan[1:], plan[-1:]]))
        o, done = task.step(plan[0].cpu().numpy().astype(np.float64))
        if done:
            o, plan = task.reset(), None

    def shares(key):
        raw = np.array([p["R_raw"] for p in probes])
        real = np.array([p["R_real"] for p in probes])
        x = np.array([p[key] for p in probes])
        ov = raw - real
        sel = ov > 1
        return {"median_share_over_gt1": float(np.median((raw[sel] - x[sel]) / ov[sel])) if sel.any() else None,
                "share_of_total_all": float((raw - x).sum() / ov.sum()),
                "mean_over_after": float((x - real).mean()), "n_over_gt1": int(sel.sum())}

    out = {"env": env_name, "seed": seed, "layer_config": {k: (list(v) if isinstance(v, tuple) else v)
                                                           for k, v in cfg.items()},
           "mean_over_raw": float(np.mean([p["R_raw"] - p["R_real"] for p in probes])),
           "L1": shares("R_L1"), "L3_oracle": shares("R_L3_oracle"), "L3_deployed": shares("R_L3_deployed"),
           "probes": probes, "minutes": round((time.time() - t0) / 60, 1)}
    path = pathlib.Path("results/stage5a_deployed")
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{env_name}_seed{seed}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "probes"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=["HalfCheetah-v5", "Hopper-v5"])
    p.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22, 23, 24])
    a = p.parse_args()
    torch.set_num_threads(4)
    for env_name in a.envs:
        for seed in a.seeds:
            run(env_name, seed)
