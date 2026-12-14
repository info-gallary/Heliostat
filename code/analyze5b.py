"""Tests the pre-registered stage 5b hypotheses (Q1-Q3) and the stage 4 pivot (P5)
in RESEARCH_NOTES.md, with the same scoring and paired bootstrap as analyze4.py."""
import json
import pathlib

import numpy as np

from analyze4 import load, over, paired, score


def summary(runs, env, method):
    rs = runs.get((env, method), {})
    if not rs:
        return None
    s = [score(r) for r in rs.values()]
    return {"n_seeds": len(rs), "reward_per_step_last2": [round(float(np.mean(s)), 4), round(float(np.std(s)), 4)],
            "overestimate": round(float(np.mean([over(r) for r in rs.values()])), 3),
            "minutes_per_run": round(float(np.mean([r["total_seconds"] for r in rs.values()])) / 60, 1)}


def verdict(tests, envs, new):
    ok = lambda t: t is not None and t["ci95"][0] > 0
    lost = lambda t: t is not None and t["ci95"][1] < 0
    r1 = [tests[e][f"{new}_minus_single_reward"] for e in envs]
    r2 = [tests[e][f"single_minus_{new}_overestimate"] for e in envs]
    r3 = [tests[e][f"{new}_minus_pets_reward"] for e in envs]
    return {
        "beats_single_reward": any(ok(t) for t in r1) and not any(lost(t) for t in r1),
        "less_overestimation_per_env": {e: t is not None and t["n_positive"] >= 4 for e, t in zip(envs, r2)},
        "matches_pets_per_env": {e: t is not None and t["ci95"][1] >= 0 for e, t in zip(envs, r3)},
    }


def main():
    rng = np.random.default_rng(0)
    runs = load()
    envs = ["HalfCheetah-v5", "Hopper-v5"]  # stage 5b is fixed to these two; Walker2d (5c) and Ant (8) are separate
    report = {"table": {f"{e} {m}": summary(runs, e, m) for e in envs
                        for m in ["single", "newton", "newton_train", "l3", "pets"]}}
    for new in ["l3", "newton_train"]:
        tests = {e: {f"{new}_minus_single_reward": paired(runs, e, new, "single", score, rng),
                     f"single_minus_{new}_overestimate": paired(runs, e, "single", new, over, rng),
                     f"{new}_minus_pets_reward": paired(runs, e, new, "pets", score, rng)} for e in envs}
        v = verdict(tests, envs, new)
        if new == "l3":
            v = {"Q1": v["beats_single_reward"], "Q2_per_env": v["less_overestimation_per_env"],
                 "Q3_per_env": v["matches_pets_per_env"]}
            v["kill"] = not v["Q1"] and not any(v["Q2_per_env"].values())
        else:
            v = {"P5": v["beats_single_reward"] or all(v["less_overestimation_per_env"].values()), **v}
        report[new] = {"tests": tests, "verdict": v}
    text = json.dumps(report, indent=2)
    print(text)
    pathlib.Path("results/stage5b_analysis.json").write_text(text)


if __name__ == "__main__":
    main()
