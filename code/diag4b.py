"""Stage 4b: why does the Newton layer raise overestimation? Hypotheses D0-D3
are fixed in RESEARCH_NOTES.md before running.

For each probe state we plan twice (without and with the layer) and roll each
plan out four ways: model without the layer (R_raw), model with the layer at
the calibrated tolerance (R_layer), model with the layer at zero tolerance
(R_proj0) and the simulator (R_real).
"""
import argparse
import json
import pathlib

import numpy as np
import torch

from exploit_test import DEV, Ensemble, train
from exploit_test2 import Task, collect_random
from mbrl_compare import Imagination, cem
from newton_layer import Kinematics, build


@torch.no_grad()
def imagine(task, model, layer, obs, plan):
    """Member-0 rollout of one plan. Returns return and the summed layer correction (x, z)."""
    o = torch.as_tensor(obs, dtype=torch.float32, device=DEV)[None]
    ret, alive, shift, active = 0.0, True, np.zeros(2), 0
    for t in range(len(plan)):
        a = plan[t:t + 1]
        nxt = model.step(o, a, 0)
        if layer is not None:
            out = layer(o, nxt)
            d = (out - nxt)[0, task.nq_obs:task.nq_obs + 2].cpu().numpy()
            shift += d
            active += int(np.abs(d).max() > 1e-6)
            nxt = out
        if alive:
            ret += float(task.reward(nxt, a)[0])
        alive = alive and bool(task.healthy(nxt)[0])
        o = nxt
    return ret, shift, active


def real(task, state, plan):
    task.set_state(state)
    ret = 0.0
    for a in plan.cpu().numpy().astype(np.float64):
        o, done = task.step(a)
        ret += float(task.reward(torch.as_tensor(o), torch.as_tensor(a)))
        if done:
            break
    return ret


def run(env_name, seed, steps=150, every=10, horizon=15, warmup=10000):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    task = Task(env_name)
    task.env.reset(seed=seed)
    ckpt = torch.load(f"results/kinematics_{env_name}.pt", map_location=DEV)
    m = task.u.model
    kin = Kinematics(m.nv, m.nq - 2).to(DEV)
    kin.load_state_dict(ckpt["state"])
    layer, layer0 = build(task.env, kin, tol=ckpt["tol"]), build(task.env, kin, tol=0.0)
    model = Ensemble(5, task.obs_dim, task.act_dim).to(DEV)
    obs, act, nxt = map(np.array, zip(*collect_random(task, warmup, rng)))
    train(model, obs, act, nxt, epochs=40, rng=rng)

    # D0: how often the layer touches the model's predictions on its training inputs.
    with torch.no_grad():
        o = torch.as_tensor(obs, dtype=torch.float32, device=DEV)
        a = torch.as_tensor(act, dtype=torch.float32, device=DEV)
        pred = model.step(o, a, 0)
        d0_frac = float(((layer(o, pred) - pred).abs().max(-1).values > 1e-5).float().mean())

    single, newton = Imagination(task, model, "single", layer), Imagination(task, model, "newton", layer)
    o, plan, probes = task.reset(), None, []
    for step in range(steps):
        state = task.state()
        if step % every == 0:
            row = {}
            for tag, imag in (("single", single), ("newton", newton)):
                p = cem(imag, o, horizon, task.act_dim)
                r_raw, _, _ = imagine(task, model, None, o, p)
                r_layer, shift, active = imagine(task, model, layer, o, p)
                r_proj0, _, _ = imagine(task, model, layer0, o, p)
                row[tag] = {"R_raw": r_raw, "R_layer": r_layer, "R_proj0": r_proj0, "R_real": real(task, state, p),
                            "shift_x": float(shift[0]), "shift_z": float(shift[1]), "active_steps": active}
                o = task.set_state(state)
            probes.append(row)
        plan = cem(single, o, horizon, task.act_dim, init=None if plan is None else torch.cat([plan[1:], plan[-1:]]))
        o, done = task.step(plan[0].cpu().numpy().astype(np.float64))
        if done:
            o, plan = task.reset(), None
    out = {"env": env_name, "seed": seed, "d0_frac_changed": d0_frac, "probes": probes}
    path = pathlib.Path("results/stage4b")
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{env_name}_seed{seed}.json").write_text(json.dumps(out, indent=1))
    print(f"{env_name} seed {seed}: D0 {d0_frac:.4f}, {len(probes)} probes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--envs", nargs="+", default=["HalfCheetah-v5", "Hopper-v5"])
    p.add_argument("--seeds", type=int, nargs="+", default=[20, 21, 22, 23, 24])
    p.add_argument("--steps", type=int, default=150)
    a = p.parse_args()
    torch.set_num_threads(4)
    for env_name in a.envs:
        for seed in a.seeds:
            run(env_name, seed, steps=a.steps)
