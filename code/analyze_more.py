"""Tests of the later pre-registered stages in RESEARCH_NOTES.md, with the scoring and paired
bootstrap of analyze4.py (numpy only, safe to run beside training):
  stage 5c (Walker2d) and stage 8 (Ant): Q1-Q3 on each robot alone, for the stage 5b method
  stage 7: S1 (l3 - ss), S2 (ss_l3 - ss), S3 (overestimation counts), per robot
A test is reported with its seeds; verdicts count only with all 5 seeds (10-14)."""
import json
import pathlib

import numpy as np

from analyze4 import load, over, paired, score

SEEDS = [10, 11, 12, 13, 14]


def method_5b():
    """l3, or l3_critic if the stage 5b kill condition was met (results/stage5b_analysis.json)."""
    f = pathlib.Path("results/stage5b_analysis.json")
    if not f.exists():
        return None
    return "l3_critic" if json.loads(f.read_text())["l3"]["verdict"]["kill"] else "l3"


def complete(runs, env, *methods):
    return all(set(SEEDS) <= set(runs.get((env, m), {})) for m in methods)


def table(runs, env, methods):
    out = {}
    for m in methods:
        rs = runs.get((env, m), {})
        if rs:
            out[m] = {"seeds": sorted(rs), "reward_last2": round(float(np.mean([score(r) for r in rs.values()])), 4),
                      "overestimate": round(float(np.mean([over(r) for r in rs.values()])), 3),
                      "minutes": round(float(np.mean([r["total_seconds"] for r in rs.values()])) / 60, 1)}
    return out


def main():
    rng = np.random.default_rng(0)
    runs = load()
    new = method_5b()
    report = {"stage5b_method": new}
    for stage, env in [("5c", "Walker2d-v5"), ("8", "Ant-v5")]:
        rep = {"table": table(runs, env, ["single", "pets", "l3", "l3_critic", "ss", "ss_l3"])}
        if new is not None:
            q1 = paired(runs, env, new, "single", score, rng)
            q2 = paired(runs, env, "single", new, over, rng)
            q3 = paired(runs, env, new, "pets", score, rng)
            rep["tests"] = {"Q1_reward_vs_single": q1, "Q2_overestimate_single_minus_new": q2, "Q3_reward_vs_pets": q3}
            if complete(runs, env, new, "single", "pets"):
                rep["verdict"] = {"Q1": q1["ci95"][0] > 0, "Q2": q2["n_positive"] >= 4, "Q3": q3["ci95"][1] >= 0}
        report[f"stage{stage}_{env}"] = rep
    s7 = {}
    for env in ["Hopper-v5", "HalfCheetah-v5", "Walker2d-v5", "Ant-v5"]:
        t = {"S1_l3_minus_ss_reward": paired(runs, env, "l3", "ss", score, rng),
             "S2_ss_l3_minus_ss_reward": paired(runs, env, "ss_l3", "ss", score, rng),
             "S3_single_minus_ss_overestimate": paired(runs, env, "single", "ss", over, rng),
             "S3_ss_minus_ss_l3_overestimate": paired(runs, env, "ss", "ss_l3", over, rng)}
        if any(v is not None for v in t.values()):
            s7[env] = {"table": table(runs, env, ["single", "l3", "ss", "ss_l3"]), "tests": t,
                       "complete": complete(runs, env, "l3", "ss", "ss_l3", "single")}
    done = [e for e in s7 if s7[e]["complete"]]
    if done:
        s2 = [s7[e]["tests"]["S2_ss_l3_minus_ss_reward"] for e in done]
        s7["verdict_on_complete_envs"] = {
            "envs": done,
            "S1_favours_cone": {e: s7[e]["tests"]["S1_l3_minus_ss_reward"]["ci95"][0] > 0 for e in done},
            "S2": any(t["ci95"][0] > 0 for t in s2) and not any(t["ci95"][1] < 0 for t in s2),
            "S3_ss_less_over_than_single": {e: s7[e]["tests"]["S3_single_minus_ss_overestimate"]["n_positive"] >= 4
                                           for e in done},
            "S3_ss_l3_less_over_than_ss": {e: s7[e]["tests"]["S3_ss_minus_ss_l3_overestimate"]["n_positive"] >= 4
                                          for e in done}}
    report["stage7"] = s7
    text = json.dumps(report, indent=1)
    print(text)
    pathlib.Path("results/stage5c_7_8_analysis.json").write_text(text)


if __name__ == "__main__":
    main()
