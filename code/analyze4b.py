"""Tests the pre-registered stage 4b hypotheses (D0-D3) in RESEARCH_NOTES.md."""
import collections
import json
import pathlib

import numpy as np


def main():
    runs = collections.defaultdict(list)
    for f in sorted(pathlib.Path("results/stage4b").glob("*.json")):
        r = json.loads(f.read_text())
        runs[r["env"]].append(r)
    report = {}
    for env, rs in sorted(runs.items()):
        per_seed = []
        shares = []
        for r in rs:
            s = [p["single"] for p in r["probes"]]
            n = [p["newton"] for p in r["probes"]]
            mean = lambda rows, f: float(np.mean([f(x) for x in rows]))
            per_seed.append({
                "seed": r["seed"],
                "d0_frac_changed": r["d0_frac_changed"],
                "newton_layer_minus_raw": mean(n, lambda x: x["R_layer"] - x["R_raw"]),
                "single_layer_minus_raw": mean(s, lambda x: x["R_layer"] - x["R_raw"]),
                "single_overestimate_raw": mean(s, lambda x: x["R_raw"] - x["R_real"]),
                "newton_overestimate_layer": mean(n, lambda x: x["R_layer"] - x["R_real"]),
                "single_real": mean(s, lambda x: x["R_real"]),
                "newton_real": mean(n, lambda x: x["R_real"]),
                "newton_shift_x": mean(n, lambda x: x["shift_x"]),
                "single_shift_x": mean(s, lambda x: x["shift_x"]),
                "newton_shift_z": mean(n, lambda x: x["shift_z"]),
                "single_shift_z": mean(s, lambda x: x["shift_z"]),
            })
            shares += [(x["R_raw"] - x["R_proj0"]) / (x["R_raw"] - x["R_real"]) for x in s if x["R_raw"] - x["R_real"] > 1]
        d0 = [x["d0_frac_changed"] for x in per_seed]
        report[env] = {
            "per_seed": per_seed,
            "D0_mean_frac": float(np.mean(d0)), "D0_max_frac": float(np.max(d0)),
            "D1_seeds_positive": sum(x["newton_layer_minus_raw"] > 0 for x in per_seed),
            "D2_seeds_negative": sum(x["single_layer_minus_raw"] < 0 for x in per_seed),
            "D3_n_probes": len(shares),
            "D3_median_share_removed": float(np.median(shares)) if shares else None,
            "D3_share_quartiles": np.percentile(shares, [25, 75]).tolist() if shares else None,
        }
    c = report.get("HalfCheetah-v5")
    verdict = {"D0": all(r["D0_mean_frac"] < 0.02 for r in report.values())}
    if c:
        verdict.update({"D1": c["D1_seeds_positive"] >= 4, "D2": c["D2_seeds_negative"] >= 4,
                        "D3": c["D3_median_share_removed"] is not None and c["D3_median_share_removed"] < 0.25})
    report["verdict"] = verdict
    text = json.dumps(report, indent=2)
    print(text)
    pathlib.Path("results/stage4b_analysis.json").write_text(text)


if __name__ == "__main__":
    main()
