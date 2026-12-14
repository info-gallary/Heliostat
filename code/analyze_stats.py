"""Review-response statistics (stage 11, declared in RESEARCH_NOTES.md 2026-11-08). CPU only.

1. Stage 5a removal shares: the pre-registered statistic (median share over probes with
   overestimation > 1) and the share of the total overestimation removed over all probes, for the
   oracle projection (results/stage5a) and, when available, for the deployed layer on the same probes
   (results/stage5a_deployed).
2. Paired RL comparisons on seeds 10-14 (pre-registered) and 10-19 (extension): mean difference,
   95% percentile interval of the exact bootstrap (all resamples enumerated), seeds positive, exact two-sided sign test,
   exact Wilcoxon signed-rank test.
Writes results/stats_review.json and prints a summary.
"""
import collections
import json
import itertools
import pathlib

import numpy as np
from scipy.special import gammaln
from scipy.stats import binomtest, wilcoxon

from analyze4 import load, over, score

PAIRS = [("l3", "single"), ("ss_l3", "ss"), ("l3", "ss"), ("l3", "pets"), ("ss_l3", "single"), ("ss", "single"),
         ("l3", "ss_l3"),
         ("l3_critic", "single"), ("l3_critic", "l3"), ("l3_critic", "pets"),  # stage 12 K1, K2, K3
         ("l3_agree", "single"), ("l3_agree", "l3_critic"), ("l3_agree", "l3"), ("l3_agree", "pets"),  # stage 14
         ("pets_min", "single"), ("l3_agree", "pets_min"), ("pets_min", "pets"),  # stage 15
         ("l3m12_agree", "single"), ("l3mr_agree", "single"), ("l3m12_agree", "l3_agree"), ("l3mr_agree", "l3_agree"),  # 16
         ("pets_l3_agree", "pets_min"), ("pets_l3_agree", "l3_agree"),  # stage 17 F1/F2, F3
         ("l3_agree", "twin_agree"), ("twin_agree", "single")]  # stage 19 S1/S2, S3
ABLATIONS = ["l3_mu0", "l3_mu5", "l3_f10", "l3_k2"]
# stage 13 (declared 2026-11-11): TD-MPC2, seeds 10-14, reward only (it plans with a learned value function, so
# overestimation is not comparable). l3 and single are the declared comparisons; l3_agree is descriptive.
PAIRS13 = [("l3", "tdmpc2"), ("single", "tdmpc2"), ("l3_agree", "tdmpc2")]
# stage 18 (declared 2026-11-24): three times the data (18 iterations), Hopper and HalfCheetah, seeds 10-14.
# L1 = l3_agree - single, L2 = pets_l3_agree - pets_min; the rest descriptive.
PAIRS18 = [("l3_agree", "single"), ("pets_l3_agree", "pets_min"), ("pets_min", "single"), ("l3_agree", "pets_min"),
           ("pets_l3_agree", "l3_agree")]


def load18(folder="results/stage18"):
    runs = collections.defaultdict(dict)
    for f in pathlib.Path(folder).glob("*.json"):
        r = json.loads(f.read_text())
        runs[(r["env"], r["method"])][r["seed"]] = r
    return runs


def load13(runs, folder="results/stage13"):
    """Add the TD-MPC2 result files to runs as method "tdmpc2". Their score is the mean reward per step over the
    last 800 training steps, the same quantity score() takes from the last two 400-step iterations; it is wrapped
    as a one-entry log so score() returns it unchanged."""
    for f in sorted(pathlib.Path(folder).glob("*_tdmpc2_seed*.json")):
        r = json.loads(f.read_text())
        runs[(r["env"], "tdmpc2")][r["seed"]] = {"log": [{"reward_per_step": r["reward_per_step_last800"]}]}
    return runs


def removal(probes, key, raw="R_raw"):
    r = np.array([p[raw] for p in probes])
    real = np.array([p["R_real"] for p in probes])
    x = np.array([p[key] for p in probes])
    ov = r - real
    sel = ov > 1
    s = (r[sel] - x[sel]) / ov[sel]
    return {"median_share_over_gt1": float(np.median(s)), "iqr_over_gt1": np.percentile(s, [25, 75]).round(3).tolist(),
            "share_of_total_all": float((r - x).sum() / ov.sum()), "mean_over_after": float((x - real).mean()),
            "mean_over_raw": float(ov.mean()), "n": len(probes), "n_over_gt1": int(sel.sum())}


def stage5a():
    out = {}
    for name, folder, keys in [("oracle_stage5a", "results/stage5a", {"L1": "R_L1", "L3_oracle": "R_L3"}),
                               ("rerun_5aD", "results/stage5a_deployed",
                                {"L1": "R_L1", "L3_oracle": "R_L3_oracle", "L3_deployed": "R_L3_deployed"})]:
        probes = collections.defaultdict(list)
        seeds = collections.defaultdict(list)
        for f in sorted(pathlib.Path(folder).glob("*.json")):
            r = json.loads(f.read_text())
            probes[r["env"]] += r["probes"]
            seeds[r["env"]].append(r["seed"])
        if probes:
            out[name] = {env: {"seeds": seeds[env], **{k: removal(ps, v) for k, v in keys.items()}}
                         for env, ps in probes.items()}
    return out


_COMPS = {}


def exact_boot_ci(d):
    """95% percentile interval of the exact bootstrap distribution of the mean: every one of the n^n resamples,
    grouped into the C(2n-1, n) distinct multisets with multinomial weights (92,378 for n = 10). This is the
    10,000-resample percentile bootstrap in the limit of infinitely many resamples, so no Monte Carlo noise."""
    n = len(d)
    if n not in _COMPS:
        k = np.array([np.bincount(c, minlength=n) for c in itertools.combinations_with_replacement(range(n), n)])
        _COMPS[n] = (k, np.exp(gammaln(n + 1) - gammaln(k + 1).sum(1) - n * np.log(n)))
    k, w = _COMPS[n]
    m = k @ d / n
    o = np.argsort(m, kind="stable")
    cdf = np.cumsum(w[o])
    return [float(m[o][np.searchsorted(cdf, q - 1e-12)]) for q in (0.025, 0.975)]


def paired(runs, env, a, b, fn, seeds):
    common = [s for s in seeds if s in runs.get((env, a), {}) and s in runs.get((env, b), {})]
    if len(common) < 2:
        return None
    d = np.array([fn(runs[(env, a)][s]) - fn(runs[(env, b)][s]) for s in common])
    npos, nz = int((d > 0).sum()), int((d != 0).sum())
    res = {"seeds": common, "mean_diff": float(d.mean()), "ci95": np.round(exact_boot_ci(d), 4).tolist(),
           "n_positive": npos, "sign_p": float(binomtest(npos, nz, 0.5).pvalue) if nz else None,
           "diffs": d.round(4).tolist()}
    if nz >= 2:
        res["wilcoxon_p"] = float(wilcoxon(d, method="exact").pvalue)
    return res


def main():
    runs = load13(load())
    report = {"stage5a": stage5a(), "rl": {}}
    for env in ["Hopper-v5", "HalfCheetah-v5", "Ant-v5"]:
        for label, seeds in [("seeds10_14", range(10, 15)), ("seeds10_19", range(10, 20))]:
            for metric, fn in [("reward", score), ("overestimation", over)]:
                for a, b in PAIRS + [(ab, "l3") for ab in ABLATIONS]:
                    r = paired(runs, env, a, b, fn, list(seeds))
                    if r is not None:
                        report["rl"][f"{env}|{label}|{metric}|{a}-{b}"] = r
        for a, b in PAIRS13:
            r = paired(runs, env, a, b, score, list(range(10, 15)))
            if r is not None:
                report["rl"][f"{env}|seeds10_14|reward|{a}-{b}"] = r
    runs18 = load18()
    for env in ["Hopper-v5", "HalfCheetah-v5"]:
        for metric, fn in [("reward", score), ("overestimation", over)]:
            for a, b in PAIRS18:
                r = paired(runs18, env, a, b, fn, list(range(10, 15)))
                if r is not None:
                    report["rl"][f"{env}|s18_seeds10_14|{metric}|{a}-{b}"] = r
    pathlib.Path("results/stats_review.json").write_text(json.dumps(report, indent=1))
    for name, envs in report["stage5a"].items():
        for env, d in envs.items():
            for k, v in d.items():
                if k != "seeds":
                    print(f"{name} {env} {k}: median share {v['median_share_over_gt1']:.3f} (n={v['n_over_gt1']}), "
                          f"share of total {v['share_of_total_all']:.3f} (n={v['n']}), "
                          f"over {v['mean_over_raw']:.1f} -> {v['mean_over_after']:.1f}")
    for k, r in report["rl"].items():
        print(f"{k}: {r['mean_diff']:+.3f} CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] "
              f"{r['n_positive']}/{len(r['seeds'])} sign p={r['sign_p']:.4f} wilcoxon p={r.get('wilcoxon_p', float('nan')):.4f}")


if __name__ == "__main__":
    main()
