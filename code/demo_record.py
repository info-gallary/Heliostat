"""Recordings for the demonstration GIFs (2026-11-11). GPU: queue only. Writes results/demo/*.npz.

Two modes, both reuse the experiment code unchanged and only keep states that the experiments discard:

closed   Re-runs one stage 5b MPC run with mbrl_compare.run and records the real state after every
         simulator step. Runs are deterministic per seed, so this is the run reported in Table 3; the
         per-iteration rewards are checked against the published result file, which is then restored
         byte for byte. Seed rule (declared before rendering): Hopper seed 13, the seed with the median
         l3 - single reward gain among the pre-registered seeds 10-14.
imagine  The stage 5a-D probe protocol of physics5d.run (same construction order and the same CEM calls,
         so the same random streams), keeping for every probe the real execution of the plan, the world
         model's imagined states and the imagined states through the deployed layer. The oracle and L1
         scores are skipped (they use no randomness). Returns are compared with the stored probes of
         Table 2, run 2.

Usage: python demo_record.py closed --env Hopper-v5 --method l3 --seed 13
       python demo_record.py imagine --env HalfCheetah-v5 --seed 20
"""
import argparse
import json
import pathlib

import numpy as np
import torch

OUT = pathlib.Path("results/demo")


def closed(env_name, method, seed):
    import mbrl_compare as mc
    from exploit_test2 import Task

    published_path = pathlib.Path(f"results/stage4/{env_name}_{method}_seed{seed}.json")
    published = published_path.read_bytes() if published_path.exists() else None
    rec = {"it": -1, "events": [], "preds": []}
    step0, set0, reset0 = Task.step, Task.set_state, Task.reset

    def log(kind, task, act=None, r=0.0, done=False):
        if rec["it"] >= 0:
            a = np.zeros(task.act_dim) if act is None else np.asarray(act, dtype=np.float64).copy()
            rec["events"].append((kind, rec["it"], task.u.data.qpos.copy(), task.u.data.qvel.copy(), a, r, done))

    def step(self, act):
        o, done = step0(self, act)
        if rec["it"] >= 0:
            log(0, self, act, float(self.reward(torch.as_tensor(o), torch.as_tensor(act))), done)
        return o, done

    def set_state(self, st):
        o = set0(self, st)
        log(1, self)
        return o

    def reset(self):
        o = reset0(self)
        log(2, self)
        return o

    init0, returns0 = mc.Imagination.__init__, mc.Imagination.returns

    def init(self, *a, **k):
        init0(self, *a, **k)
        rec["it"] += 1  # one Imagination per iteration; the warm-up before iteration 0 is not recorded

    def returns(self, obs, acts, project=True):
        r = returns0(self, obs, acts, project)
        if acts.shape[0] == 1:  # only the run's every-25-steps check uses a batch of one plan
            rec["preds"].append((rec["it"], len(rec["events"]), float(r[0])))
        return r

    Task.step, Task.set_state, Task.reset = step, set_state, reset
    mc.Imagination.__init__, mc.Imagination.returns = init, returns
    try:
        result = mc.run(env_name, method, seed, iters=6, steps=400, horizon=15, warmup=10000)
    finally:
        if published is not None:
            published_path.write_bytes(published)
    new = [x["reward_per_step"] for x in result["log"]]
    old = [x["reward_per_step"] for x in json.loads(published)["log"]] if published else None
    match = old is not None and max(abs(a - b) for a, b in zip(new, old)) < 1e-9
    kind, it, qpos, qvel, act, rew, done = map(np.array, zip(*rec["events"]))
    meta = {"mode": "closed", "env": env_name, "method": method, "seed": seed, "rewards_new": new,
            "rewards_published": old, "matches_published": bool(match), "log": result["log"]}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{env_name}_{method}_seed{seed}_closed.npz", kind=kind, it=it, qpos=qpos,
                        qvel=qvel, act=act, rew=rew, done=done, preds=np.array(rec["preds"]),
                        meta=json.dumps(meta))
    print(json.dumps({k: v for k, v in meta.items() if k != "log"}), flush=True)


def imagine(env_name, seed, steps=150, every=10, horizon=15, warmup=10000):
    from exploit_test import DEV, Ensemble, train
    from exploit_test2 import Task, collect_random
    from mbrl_compare import Imagination, cem, l3_config
    from newton_layer import Kinematics, build
    from physics5 import RobotPhysics
    from physics5 import imagine as imagine5
    from robot_torch import ContactLayer

    @torch.no_grad()
    def rollout(task, model, obs, plan, layer):
        """physics5.imagine (raw) or physics5d.imagine_deployed (layer), keeping the imagined states."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=DEV)[None]
        ret, alive, states = 0.0, True, []
        for t in range(len(plan)):
            a = plan[t:t + 1]
            nxt = model.step(o, a, 0) if layer is None else layer(o, a, model.step(o, a, 0))
            if alive:
                ret += float(task.reward(nxt, a)[0])
            alive = alive and bool(task.healthy(nxt)[0])
            states.append(nxt[0].double().cpu().numpy())
            o = nxt
        return np.array(states), ret

    def real(task, state, plan):
        """physics5.real_return, keeping the real states."""
        task.set_state(state)
        ret, qs, vs = 0.0, [], []
        for a in plan.cpu().numpy().astype(np.float64):
            o, done = task.step(a)
            ret += float(task.reward(torch.as_tensor(o), torch.as_tensor(a)))
            qs.append(task.u.data.qpos.copy())
            vs.append(task.u.data.qvel.copy())
            if done:
                break
        return np.array(qs), np.array(vs), ret

    # Construction in the order of physics5d.run, so the torch random stream is the same.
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
    layer = ContactLayer(task.env, **{"fista_iters": 50, **l3_config(env_name)})
    model = Ensemble(5, task.obs_dim, task.act_dim).to(DEV)
    obs, act, nxt = map(np.array, zip(*collect_random(task, warmup, rng)))
    train(model, obs, act, nxt, epochs=40, rng=rng)

    single = Imagination(task, model, "single", None)
    o, plan, probes = task.reset(), None, []
    for step in range(steps):
        state = task.state()
        if step % every == 0:
            p = cem(single, o, horizon, task.act_dim)
            # Same calls in the same order as physics5d.run; the L1 and oracle results are discarded.
            raw_s, r_raw = rollout(task, model, o, p, None)
            rq, rv, r_real = real(task, state, p)
            imagine5(task, model, o, p, newton=newton0)
            imagine5(task, model, o, p, phys=phys, level="L3")
            dep_s, r_dep = rollout(task, model, o, p, layer)
            probes.append({"step": step, "q0": state[0], "v0": state[1], "plan": p.cpu().numpy().astype(np.float64),
                           "raw": raw_s, "dep": dep_s, "real_q": rq, "real_v": rv,
                           "R_raw": r_raw, "R_dep": r_dep, "R_real": r_real})
            o = task.set_state(state)
        plan = cem(single, o, horizon, task.act_dim, init=None if plan is None else torch.cat([plan[1:], plan[-1:]]))
        o, done = task.step(plan[0].cpu().numpy().astype(np.float64))
        if done:
            o, plan = task.reset(), None

    stored = pathlib.Path(f"results/stage5a_deployed/{env_name}_seed{seed}.json")
    match = None
    if stored.exists():
        ref = json.loads(stored.read_text())["probes"]
        match = max(max(abs(a["R_raw"] - b["R_raw"]), abs(a["R_real"] - b["R_real"]),
                        abs(a["R_dep"] - b["R_L3_deployed"])) for a, b in zip(probes, ref))
    n, H = len(probes), horizon
    pad = lambda key, dim: np.array([np.pad(p[key], ((0, H - len(p[key])), (0, 0)), constant_values=np.nan)
                                     if len(p[key]) else np.full((H, dim), np.nan) for p in probes])
    meta = {"mode": "imagine", "env": env_name, "seed": seed, "max_abs_diff_vs_table2_run2": match,
            "nq_obs": task.nq_obs, "dt": float(task.u.dt)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{env_name}_seed{seed}_imagine.npz",
                        step=np.array([p["step"] for p in probes]), q0=np.array([p["q0"] for p in probes]),
                        v0=np.array([p["v0"] for p in probes]), plan=np.array([p["plan"] for p in probes]),
                        raw=np.array([p["raw"] for p in probes]), dep=np.array([p["dep"] for p in probes]),
                        real_q=pad("real_q", m.nq), real_v=pad("real_v", m.nv),
                        real_len=np.array([len(p["real_q"]) for p in probes]),
                        R_raw=np.array([p["R_raw"] for p in probes]), R_dep=np.array([p["R_dep"] for p in probes]),
                        R_real=np.array([p["R_real"] for p in probes]), meta=json.dumps(meta))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["closed", "imagine"])
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--method", default="l3")
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    if a.mode == "closed":
        closed(a.env, a.method, a.seed)
    else:
        imagine(a.env, a.seed)
