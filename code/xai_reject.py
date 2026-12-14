r"""Exploratory: what does the L3 layer reject in the plans a CEM planner finds through a raw world model?

Declared in RESEARCH_NOTES.md (2026-12-06 23:00) before it was run. Descriptive only.
Usage: python xai_reject.py [--envs ...] [--seeds 30 31 32] [--starts 30] [--warmup 10000] [--out results/xai]
"""
import argparse
import json
import pathlib

import mujoco
import numpy as np
import torch

from exploit_test import DEV, Ensemble, train
from exploit_test2 import Task, collect_random
from mbrl_compare import Imagination, cem, l3_config
from robot_torch import ContactLayer

H = 15


def dof_names(m):
    names = []
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint{j}"
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            names += ["root vx", "root vy", "root vz", "root wx", "root wy", "root wz"]
        else:
            names.append(nm)
    return names


@torch.no_grad()
def one(env_name, seed, starts, warmup):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    task = Task(env_name)
    task.env.reset(seed=seed)
    k = task.nq_obs
    layer = ContactLayer(task.env, **{"fista_iters": 50, **l3_config(env_name)})
    model = Ensemble(5, task.obs_dim, task.act_dim).to(DEV)
    data = collect_random(task, warmup + 2000, rng)
    obs, act, nxt = map(np.array, zip(*data))
    with torch.enable_grad():
        train(model, obs[:warmup], act[:warmup], nxt[:warmup], epochs=40, rng=rng)
    scale = (nxt[:warmup, k:] - obs[:warmup, k:]).std(0) + 1e-9  # typical real one-step velocity change
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=DEV)

    # control: held-out real transitions
    ho, ha, hn = t(obs[warmup:]), t(act[warmup:]), t(nxt[warmup:])
    real_rej = ((hn - layer(ho, ha, hn))[:, k:].cpu().numpy()) / scale
    # the raw model's own one-step error on the same transitions, for reference
    pred = model.step(ho, ha, 0)
    model_err = ((pred - hn)[:, k:].cpu().numpy()) / scale
    model_rej = ((pred - layer(ho, ha, pred))[:, k:].cpu().numpy()) / scale

    imag = Imagination(task, model, "single", None)
    rej, r_raw, r_cor, r_real, alive_real = [], [], [], [], []
    for _ in range(starts):
        task.reset()
        for a in rng.uniform(-1, 1, (int(rng.integers(0, 21)), task.act_dim)):
            _, done = task.step(a)
            if done:
                task.reset()
        state = task.state()
        o = task.obs()
        plan = cem(imag, o, H, task.act_dim)
        o_raw, o_cor = t(o)[None], t(o)[None]
        rj, rr, rc = [], [], []
        for h in range(H):
            a = plan[h][None]
            n_raw = model.step(o_raw, a, 0)
            rj.append(((n_raw - layer(o_raw, a, n_raw))[0, k:].cpu().numpy()) / scale)
            rr.append(float(task.reward(n_raw, a)[0]))
            n_cor = layer(o_cor, a, model.step(o_cor, a, 0))
            rc.append(float(task.reward(n_cor, a)[0]))
            o_raw, o_cor = n_raw, n_cor
        task.set_state(state)
        re, al = [], []
        dead = False
        for a in plan.cpu().numpy().astype(np.float64):
            if dead:
                re.append(0.0)
                al.append(0)
                continue
            oo, done = task.step(a)
            re.append(float(task.reward(torch.as_tensor(oo), torch.as_tensor(a))))
            al.append(1)
            dead = done
        rej.append(rj)
        r_raw.append(rr)
        r_cor.append(rc)
        r_real.append(re)
        alive_real.append(al)
    rej = np.array(rej)  # (starts, H, nv)
    return {"env": env_name, "seed": seed, "dofs": dof_names(task.u.model), "scale": scale.tolist(),
            "plan_rej_abs": np.abs(rej).mean((0, 1)).tolist(), "plan_rej_signed": rej.mean((0, 1)).tolist(),
            "plan_rej_abs_by_h": np.abs(rej).mean(0).tolist(),
            "real_rej_abs": np.abs(real_rej).mean(0).tolist(),
            "model_err_abs": np.abs(model_err).mean(0).tolist(), "model_rej_abs": np.abs(model_rej).mean(0).tolist(),
            "r_raw": np.mean(r_raw, 0).tolist(), "r_cor": np.mean(r_cor, 0).tolist(),
            "r_real": np.mean(r_real, 0).tolist(), "alive_real": np.mean(alive_real, 0).tolist(),
            "starts": starts, "warmup": warmup}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--envs", nargs="+", default=["Hopper-v5", "HalfCheetah-v5", "Ant-v5"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[30, 31, 32])
    ap.add_argument("--starts", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10000)
    ap.add_argument("--out", default="results/xai")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for env in args.envs:
        for seed in args.seeds:
            f = out / f"{env}_seed{seed}.json"
            if f.exists():
                continue
            try:
                res = one(env, seed, args.starts, args.warmup)
            except Exception as e:  # declared: a robot that fails to run is dropped and said so
                print(f"{env} seed {seed} FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            f.write_text(json.dumps(res))
            print(f"{env} seed {seed}: raw {np.sum(res['r_raw']):.2f} corrected {np.sum(res['r_cor']):.2f} "
                  f"real {np.sum(res['r_real']):.2f}; top rejected "
                  f"{sorted(zip(res['plan_rej_abs'], res['dofs']), reverse=True)[:3]}", flush=True)
