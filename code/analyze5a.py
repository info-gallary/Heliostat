"""Tests the pre-registered stage 5a hypotheses (A1-A3) in RESEARCH_NOTES.md."""
import collections
import json
import pathlib

import numpy as np

THRESHOLD = {"HalfCheetah-v5": 0.75, "Hopper-v5": 0.5}


def main():
    runs = collections.defaultdict(list)
    for f in sorted(pathlib.Path("results/stage5a").glob("*.json")):
        r = json.loads(f.read_text())
        runs[r["env"]].append(r)
    report, verdict = {}, {}
    for env, rs in sorted(runs.items()):
        ratios = [r["imag_resid_L3_p50_90_99_999"][0] / max(r["real_resid_L3_p50_90_99_999"][0], 1e-9) for r in rs]
        probes = [p for r in rs for p in r["probes"] if p["R_raw"] - p["R_real"] > 1]
        share = lambda lvl: [(p["R_raw"] - p[lvl]) / (p["R_raw"] - p["R_real"]) for p in probes]
        report[env] = {
            "seeds": [r["seed"] for r in rs],
            "real_L3_p50_per_seed": [r["real_resid_L3_p50_90_99_999"][0] for r in rs],
            "imag_L3_p50_per_seed": [r["imag_resid_L3_p50_90_99_999"][0] for r in rs],
            "A1_ratio_per_seed": [round(x, 1) for x in ratios],
            "n_probes_overestimated": len(probes),
            "median_share_removed": {lvl: float(np.median(share(lvl))) for lvl in ("R_L1", "R_L2", "R_L3")},
            "share_L3_quartiles": np.percentile(share("R_L3"), [25, 75]).tolist(),
            "mean_overestimate": {lvl: float(np.mean([p[lvl] - p["R_real"] for r in rs for p in r["probes"]]))
                                  for lvl in ("R_raw", "R_L1", "R_L2", "R_L3")},
        }
        med = report[env]["median_share_removed"]
        verdict[env] = {"A1": all(x >= 10 for x in ratios), "A2": med["R_L3"] > THRESHOLD[env],
                        "A3_L1<L2<=L3": med["R_L1"] < med["R_L2"] <= med["R_L3"]}
    verdict["kill"] = not any(v["A2"] for v in verdict.values())
    report["verdict"] = verdict
    text = json.dumps(report, indent=2)
    print(text)
    pathlib.Path("results/stage5a_analysis.json").write_text(text)


if __name__ == "__main__":
    main()
