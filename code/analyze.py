"""Tests the pre-registered stage 2 hypotheses in RESEARCH_NOTES.md."""
import json
import pathlib

import numpy as np
from scipy.stats import rankdata, spearmanr, wilcoxon

BOOT = 2000


def load():
    runs = {}
    for f in sorted(pathlib.Path("results").glob("stage2_seed*.json")):
        recs = json.loads(f.read_text())["records"]
        runs[f.stem.replace("stage2_", "")] = {
            f"{tag}.{k}": np.array([r[tag][k] for r in recs], dtype=float)
            for tag in ("plan", "rand") for k in recs[0][tag]
        }
    return runs


def paired(diff):
    """One-sided Wilcoxon (diff > 0) and the median difference."""
    p = wilcoxon(diff, alternative="greater").pvalue if np.any(diff != 0) else 1.0
    return float(p), float(np.median(diff))


def rho_ci(x, y, rng):
    rho = spearmanr(x, y)[0]
    idx = rng.integers(0, len(x), (BOOT, len(x)))
    boots = np.array([spearmanr(x[i], y[i])[0] for i in idx])
    return float(rho), np.nanpercentile(boots, [2.5, 97.5]).tolist(), boots


def partial_rho(x, y, z):
    """Spearman correlation of x and y after removing a linear effect of z on ranks."""
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])


def tests(d, rng):
    over = d["plan.pred_ret"] - d["plan.real_ret"]
    out = {
        "mean_overestimate_plan": float(over.mean()),
        "mean_overestimate_rand": float((d["rand.pred_ret"] - d["rand.real_ret"]).mean()),
    }
    for variant in ("p", "b"):
        out[f"H1_{variant}"] = paired(d[f"plan.model_raw_{variant}"] - d[f"rand.model_raw_{variant}"])
        out[f"H1b_{variant}"] = paired(d[f"plan.model_raw_{variant}"] - d[f"plan.real_raw_{variant}"])
    rho_e, ci_e, boot_e = rho_ci(over, d["plan.model_raw_p"], rng)
    rho_u, ci_u, boot_u = rho_ci(over, d["plan.disagree"], rng)
    rho_b, ci_b, _ = rho_ci(over, d["plan.model_raw_b"], rng)
    out["H2_rho_energy"] = (rho_e, ci_e)
    out["H2_rho_energy_balance"] = (rho_b, ci_b)
    out["H3_rho_disagreement"] = (rho_u, ci_u)
    out["H3_diff_energy_minus_disagreement_CI"] = np.nanpercentile(boot_e - boot_u, [2.5, 97.5]).tolist()
    out["partial_rho_energy_given_pred_return"] = partial_rho(over, d["plan.model_raw_p"], d["plan.pred_ret"])
    out["partial_rho_energy_given_disagreement"] = partial_rho(over, d["plan.model_raw_p"], d["plan.disagree"])
    return out


def main():
    rng = np.random.default_rng(0)
    runs = load()
    if not runs:
        raise SystemExit("no results/stage2_seed*.json files yet")
    report = {seed: tests(d, rng) for seed, d in runs.items()}
    pooled = {k: np.concatenate([d[k] for d in runs.values()]) for k in next(iter(runs.values()))}
    report["pooled"] = tests(pooled, rng)

    seeds = [s for s in report if s != "pooled"]
    p = report["pooled"]
    verdict = {
        "H1": p["H1_p"][0] < 0.01 and all(report[s]["H1_p"][1] > 0 for s in seeds),
        "H1b": p["H1b_p"][0] < 0.01 and all(report[s]["H1b_p"][1] > 0 for s in seeds),
        "H2": p["H2_rho_energy"][0] >= 0.3 and p["H2_rho_energy"][1][0] > 0,
    }
    verdict["kill_criterion_met"] = not verdict["H1b"] and not verdict["H2"]
    report["verdict"] = verdict
    text = json.dumps(report, indent=2)
    print(text)
    pathlib.Path("results/stage2_analysis.json").write_text(text)


if __name__ == "__main__":
    main()
