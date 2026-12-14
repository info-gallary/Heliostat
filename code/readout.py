"""Apply the pre-registered stage 12b (K1-10..K3-10) and stage 14 (G1..G3 + mechanism) tests, exactly as
declared in RESEARCH_NOTES.md, to results/stats_review.json (run analyze_stats.py first). CPU only.
Prints one line per test with the numbers it used and PASS / FAIL, and writes results/readout.json."""
import json
import pathlib

import numpy as np

ENVS = ["Hopper-v5", "HalfCheetah-v5", "Ant-v5"]
rl = json.load(open("results/stats_review.json"))["rl"]
out = {}


def get(env, metric, a, b):
    return rl.get(f"{env}|seeds10_19|{metric}|{a}-{b}")


def line(test, env, r, ok, note=""):
    if r is None:
        print(f"{test:6s} {env:15s} no data")
        out[f"{test}|{env}"] = None
        return
    n = len(r["seeds"])
    txt = (f"{test:6s} {env:15s} mean {r['mean_diff']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] "
           f"{r['n_positive']}/{n} positive, sign p={r['sign_p']:.4f}  {'PASS' if ok else 'FAIL'}"
           f"{'' if n == 10 else f'  (provisional: {n} seeds)'} {note}")
    print(txt)
    out[f"{test}|{env}"] = {"pass": bool(ok), "n": n, **{k: r[k] for k in ("mean_diff", "ci95", "n_positive", "sign_p")}}


print("== stage 12b: the critic at ten seeds")
for env in ENVS:
    r = get(env, "reward", "l3_critic", "single")
    line("K1-10", env, r, r and r["ci95"][0] > 0 and r["sign_p"] < 0.05 and r["mean_diff"] > 0)
for env in ["Hopper-v5", "HalfCheetah-v5"]:
    r = get(env, "overestimation", "l3_critic", "l3")
    line("K2-10", env, r, r and r["mean_diff"] < 0 and r["sign_p"] < 0.05, "(critic minus corrector)")
r = get("Ant-v5", "overestimation", "l3_critic", "l3")
line("K2", "Ant-v5", r, r and r["mean_diff"] < 0, "(five seeds by design; not a K2-10 test)")
for env in ENVS:
    r = get(env, "reward", "l3_critic", "pets")
    line("K3-10", env, r, r and r["ci95"][1] >= 0)

print("== stage 14: agreement scoring")
for env in ENVS:
    r = get(env, "overestimation", "l3_agree", "single")
    line("G1", env, r, r and r["ci95"][1] < 0)
for env in ENVS:
    r = get(env, "reward", "l3_agree", "single")
    line("G2", env, r, r and r["ci95"][0] > 0 and r["sign_p"] < 0.05 and r["mean_diff"] > 0)
for env in ENVS:
    r = get(env, "overestimation", "l3_agree", "l3_critic")
    line("G3", env, r, r and r["ci95"][1] < 0)
for env in ENVS:
    r = get(env, "reward", "l3_agree", "l3_critic")
    line("G3-rew", env, r, True, "(reported only)")

def three_way(r):
    """Stage 15 reading of a CI: beats (CI > 0 and >= 9 of 10 seeds), loses (CI < 0), else matches."""
    if r is None:
        return ""
    lo, hi = r["ci95"]
    return "BEATS" if lo > 0 and r["n_positive"] >= 9 else "LOSES" if hi < 0 else "MATCHES"


print("== stage 15: physics agreement vs a pessimistic five-model ensemble (pets_min)")
for env in ENVS:
    r = get(env, "overestimation", "pets_min", "single")
    line("E1", env, r, r and r["ci95"][1] < 0, "(pets_min less optimistic than single)")
for env in ENVS:
    r = get(env, "reward", "l3_agree", "pets_min")
    line("E2", env, r, True, f"(agreement {three_way(r)} the pessimistic ensemble in reward)")
for env in ENVS:
    r = get(env, "overestimation", "l3_agree", "pets_min")
    if r is not None:  # lower overestimation is better: flip the sign for the three-way reading
        flipped = {**r, "ci95": [-r["ci95"][1], -r["ci95"][0]], "n_positive": len(r["seeds"]) - r["n_positive"]}
    line("E3", env, r, True, f"(agreement {three_way(flipped) if r else ''} it in optimism)")

print("== stage 16: agreement scoring with a wrong robot model (seeds 10-14)")
for v in ("l3m12_agree", "l3mr_agree"):
    for env in ["Hopper-v5", "HalfCheetah-v5"]:
        r = rl.get(f"{env}|seeds10_14|reward|{v}-single")
        line("R1", env, r, r and r["ci95"][0] > 0, f"({v} reward above single)")
        r = rl.get(f"{env}|seeds10_14|overestimation|{v}-single")
        line("R2", env, r, r and r["ci95"][1] < 0, f"({v} overestimation below single)")
        r = rl.get(f"{env}|seeds10_14|reward|{v}-l3_agree")
        line("R-d", env, r, True, f"({v} minus true-model agreement, reward; descriptive)")

print("== stage 13: TD-MPC2 at the same budget (seeds 10-14, reward per step; reported either way, no pass/fail)")
from analyze4 import load, score  # noqa: E402
from analyze_stats import load13  # noqa: E402

runs = load13(load())
for env in ENVS:
    means = {m: [score(runs[(env, m)][s]) for s in range(10, 15) if s in runs.get((env, m), {})]
             for m in ("tdmpc2", "l3", "single", "l3_agree")}
    if not means["tdmpc2"]:
        print(f"T13    {env:15s} no TD-MPC2 data")
        continue
    print(f"T13    {env:15s} mean reward per step: " +
          ", ".join(f"{m} {np.mean(v):.3f} (n={len(v)})" for m, v in means.items() if v))
    out[f"T13-abs|{env}"] = {m: {"mean": float(np.mean(v)), "n": len(v)} for m, v in means.items() if v}
    for a in ("l3", "single", "l3_agree"):
        r = rl.get(f"{env}|seeds10_14|reward|{a}-tdmpc2")
        if r is None:
            continue
        tag = "declared" if a != "l3_agree" else "descriptive"
        print(f"T13    {env:15s} {a} - tdmpc2: mean {r['mean_diff']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] "
              f"{r['n_positive']}/{len(r['seeds'])} positive, sign p={r['sign_p']:.4f} ({tag})")
        out[f"T13|{env}|{a}"] = {"n": len(r["seeds"]), **{k: r[k] for k in ("mean_diff", "ci95", "n_positive", "sign_p")}}

def four_way(r, need):
    """Stages 17/18 reading: BEATS (CI > 0 and at least `need` seeds positive), FAVOURS (CI > 0, fewer),
    LOSES (CI < 0), else MATCHES."""
    if r is None:
        return ""
    lo, hi = r["ci95"]
    return "BEATS" if lo > 0 and r["n_positive"] >= need else "FAVOURS" if lo > 0 else "LOSES" if hi < 0 else "MATCHES"


print("== stage 17: ensemble plus layer agreement (pets_l3_agree) vs the pessimistic ensemble (seeds 10-19)")
for env in ENVS:
    r = get(env, "reward", "pets_l3_agree", "pets_min")
    v = four_way(r, 9)
    line("F1", env, r, v == "BEATS", f"(pets_l3_agree {v} pets_min in reward)")
    if r is not None:
        out[f"F1|{env}"]["reading"] = v
for env in ENVS:
    r = get(env, "overestimation", "pets_l3_agree", "pets_min")
    ok = r is not None and r["ci95"][1] < 0 and len(r["seeds"]) - r["n_positive"] >= 9
    line("F2", env, r, ok, "(pets_l3_agree less optimistic than pets_min: CI < 0 and >= 9 of 10 lower)")
for env in ENVS:
    r = get(env, "reward", "pets_l3_agree", "l3_agree")
    line("F3", env, r, True, "(pets_l3_agree minus l3_agree, reward; descriptive)")
from analyze4 import load as load4  # noqa: E402

runs4 = load4()
for env in ENVS:
    mins = {m: [runs4[(env, m)][s]["total_seconds"] / 60 for s in range(10, 20) if s in runs4.get((env, m), {})]
            for m in ("pets_l3_agree", "pets_min", "l3_agree")}
    if mins["pets_l3_agree"]:
        print(f"F-cost {env:15s} minutes per run (median): " +
              ", ".join(f"{m} {np.median(v):.0f} (n={len(v)})" for m, v in mins.items() if v))
        out[f"F-cost|{env}"] = {m: float(np.median(v)) for m, v in mins.items() if v}

print("== stage 18: three times the data (18 iterations; Hopper and HalfCheetah, seeds 10-14)")
from analyze_stats import load18  # noqa: E402

runs18 = load18()
for env in ["Hopper-v5", "HalfCheetah-v5"]:
    r = rl.get(f"{env}|s18_seeds10_14|reward|l3_agree-single")
    line("L1", env, r, r is not None and r["ci95"][0] > 0, "(l3_agree minus single, reward, CI > 0)")
    if r is not None:
        out[f"L1|{env}"]["reading"] = "persists" if r["ci95"][0] > 0 else "low-data effect"
    r = rl.get(f"{env}|s18_seeds10_14|reward|pets_l3_agree-pets_min")
    v = four_way(r, 5)
    line("L2", env, r, v == "BEATS", f"(pets_l3_agree {v} pets_min in reward)")
    if r is not None:
        out[f"L2|{env}"]["reading"] = v
    for a, b in [("pets_min", "single"), ("l3_agree", "pets_min"), ("pets_l3_agree", "l3_agree")]:
        r = rl.get(f"{env}|s18_seeds10_14|reward|{a}-{b}")
        line("L-d", env, r, True, f"({a} minus {b}, reward; descriptive)")
    for a, b in [("l3_agree", "single"), ("pets_l3_agree", "pets_min")]:
        r = rl.get(f"{env}|s18_seeds10_14|overestimation|{a}-{b}")
        line("L-o", env, r, True, f"({a} minus {b}, overestimation; descriptive)")
    for m in ("single", "pets_min", "l3_agree", "pets_l3_agree"):
        logs = [runs18[(env, m)][s]["log"] for s in range(10, 15) if s in runs18.get((env, m), {})]
        if logs:
            curve = np.mean([[x["reward_per_step"] for x in lg] for lg in logs], 0)
            print(f"curve  {env:15s} {m:14s} n={len(logs)} reward per iteration: " + " ".join(f"{c:.2f}" for c in curve))
            out[f"curve18|{env}|{m}"] = curve.tolist()

print("== stage 19: physics layer vs a second learned model as the second opinion (seeds 10-19)")
for env in ENVS:
    r = get(env, "reward", "l3_agree", "twin_agree")
    v = four_way(r, 9)
    line("S1", env, r, v == "BEATS", f"(l3_agree {v} twin_agree in reward)")
    if r is not None:
        out[f"S1|{env}"]["reading"] = v
for env in ENVS:
    r = get(env, "overestimation", "l3_agree", "twin_agree")
    ok = r is not None and r["ci95"][1] < 0 and len(r["seeds"]) - r["n_positive"] >= 9
    line("S2", env, r, ok, "(l3_agree less optimistic than twin_agree: CI < 0 and >= 9 of 10 lower)")
for env in ENVS:
    r = get(env, "reward", "twin_agree", "single")
    v = four_way(r, 9)
    line("S3", env, r, v == "BEATS", f"(twin_agree {v} single in reward)")
    if r is not None:
        out[f"S3|{env}"]["reading"] = v
    r = get(env, "overestimation", "twin_agree", "single")
    line("S3-o", env, r, True, "(twin_agree minus single, overestimation)")
for env in ENVS:
    mins = {m: [runs4[(env, m)][s]["total_seconds"] / 60 for s in range(10, 20) if s in runs4.get((env, m), {})]
            for m in ("twin_agree", "l3_agree", "single")}
    if mins["twin_agree"]:
        print(f"S-cost {env:15s} minutes per run (median): " +
              ", ".join(f"{m} {np.median(v):.0f} (n={len(v)})" for m, v in mins.items() if v))
        out[f"S-cost|{env}"] = {m: float(np.median(v)) for m, v in mins.items() if v}

print("== stage 14 mechanism (descriptive; per-run mean over checks, then mean over seeds)")
for env in ENVS:
    rows = []
    for s in range(10, 20):
        f = pathlib.Path(f"results/stage4/{env}_l3_agree_seed{s}.json")
        if f.exists():
            log = json.loads(f.read_text())["log"]
            rows.append([np.mean([x[k] for x in log]) for k in ("over_raw_mean", "over_l3_mean", "gain_pos_share")])
    if rows:
        m = np.mean(rows, 0)
        print(f"mech   {env:15s} seeds {len(rows)}: Jr-J {m[0]:+.2f}, Jp-J {m[1]:+.2f}, share g>0 {m[2]:.2f}")
        out[f"mech|{env}"] = {"n": len(rows), "over_raw": m[0], "over_l3": m[1], "gain_pos_share": m[2]}
pathlib.Path("results/readout.json").write_text(json.dumps(out, indent=1, default=float))
