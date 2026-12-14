"""Tests the pre-registered stage 4 hypotheses in RESEARCH_NOTES.md."""
import collections
import json
import pathlib

import numpy as np

BOOT = 10000


def load():
    runs = collections.defaultdict(dict)
    for f in pathlib.Path("results/stage4").glob("*.json"):
        r = json.loads(f.read_text())
        runs[(r["env"], r["method"])][r["seed"]] = r
    return runs


def score(run):
    log = run["log"]
    return float(np.mean([x["reward_per_step"] for x in log[-2:]]))


def over(run):
    return float(np.mean([x["overestimate_mean"] for x in run["log"]]))


def paired(runs, env, a, b, fn, rng):
    seeds = sorted(set(runs[(env, a)]) & set(runs[(env, b)]))
    if not seeds:
        return None
    d = np.array([fn(runs[(env, a)][s]) - fn(runs[(env, b)][s]) for s in seeds])
    boots = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
    return {"seeds": seeds, "mean_diff": float(d.mean()), "ci95": np.percentile(boots, [2.5, 97.5]).tolist(),
            "n_positive": int((d > 0).sum()), "diffs": d.round(4).tolist()}


def main():
    rng = np.random.default_rng(0)
    runs = load()
    envs = sorted({e for e, _ in runs})
    report = {"table": {}}
    for env in envs:
        for method in ["single", "newton", "pets", "pets_newton"]:
            rs = runs.get((env, method), {})
            if rs:
                report["table"][f"{env} {method}"] = {
                    "n_seeds": len(rs),
                    "reward_per_step_last2": [round(float(np.mean([score(r) for r in rs.values()])), 4),
                                              round(float(np.std([score(r) for r in rs.values()])), 4)],
                    "overestimate": round(float(np.mean([over(r) for r in rs.values()])), 3),
                    "minutes_per_run": round(float(np.mean([r["total_seconds"] for r in rs.values()])) / 60, 1),
                }
    tests = {}
    for env in envs:
        tests[env] = {
            "P1_newton_minus_single_reward": paired(runs, env, "newton", "single", score, rng),
            "P2_single_minus_newton_overestimate": paired(runs, env, "single", "newton", over, rng),
            "P3_newton_minus_pets_reward": paired(runs, env, "newton", "pets", score, rng),
            "P4_pets_newton_minus_pets_reward": paired(runs, env, "pets_newton", "pets", score, rng),
        }
    report["tests"] = tests
    ok = lambda t: t is not None and t["ci95"][0] > 0
    lost = lambda t: t is not None and t["ci95"][1] < 0
    p1 = [ok(tests[e]["P1_newton_minus_single_reward"]) for e in envs]
    p1_loss = [lost(tests[e]["P1_newton_minus_single_reward"]) for e in envs]
    p2 = [tests[e]["P2_single_minus_newton_overestimate"] is not None
          and tests[e]["P2_single_minus_newton_overestimate"]["n_positive"] >= 4 for e in envs]
    p3 = [tests[e]["P3_newton_minus_pets_reward"] is not None
          and tests[e]["P3_newton_minus_pets_reward"]["ci95"][1] >= 0 for e in envs]
    report["verdict"] = {
        "P1": any(p1) and not any(p1_loss),
        "P2_per_env": dict(zip(envs, p2)),
        "P3_per_env": dict(zip(envs, p3)),
        "P4_per_env": {e: ok(tests[e]["P4_pets_newton_minus_pets_reward"]) for e in envs},
    }
    report["verdict"]["kill_or_pivot"] = not report["verdict"]["P1"] and not any(p2)
    text = json.dumps(report, indent=2)
    print(text)
    pathlib.Path("results/stage4_analysis.json").write_text(text)


if __name__ == "__main__":
    main()
