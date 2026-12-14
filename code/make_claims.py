r"""Paper text and numbers that depend on stages 17 and 18, written by rule from their pre-registered readings
(RESEARCH_NOTES.md, "Stages 17 and 18", declared 2026-11-24 07:30), so the wording follows the declared mapping and
not a choice made after seeing the data. CPU only (numpy, matplotlib). Run after analyze_stats.py and readout.py.

Writes
  paper/claims_s1718.tex      macros \SXVIIabs \SXVIIintro \SXVIIbody \SXVIIconcl and \SXVIIIabs \SXVIIIbody \SXVIIIconcl
  paper/tab_main.tex          body of the main results table (Table 2): seeds 10-19, every method, three robots
  figures/fig_s18_curves.pdf  reward per iteration at three times the data (only once stage 18 is complete)

Until a stage has all its seeds, its macros print a red [pending ...] marker, so an unfinished paper cannot pass for
a finished one. Declared mapping (F1 and L2; L2 needs 5 of 5 seeds for BEATS):
  BEATS   -> "the layer adds to the pessimistic ensemble there"
  MATCHES -> "the layer adds no reward on top of the ensemble there", with F2
  LOSES   -> reported as a failure
  FAVOURS -> CI above zero but below the seed bar: reported, and no claim that the layer adds
  L1      -> "the agreement gain persists at three times the data there" / "the gain there is a low-data effect"
Usage: python make_claims.py [results/readout.json] [results/stats_review.json]
"""
import json
import pathlib
import sys

import numpy as np

from analyze4 import load, over, score
from analyze_stats import load13, load18

READOUT = sys.argv[1] if len(sys.argv) > 1 else "results/readout.json"
STATS = sys.argv[2] if len(sys.argv) > 2 else "results/stats_review.json"
ro = json.load(open(READOUT))
rl = json.load(open(STATS))["rl"]
ENVS = ["Hopper-v5", "HalfCheetah-v5", "Ant-v5"]
PLANAR = ["Hopper-v5", "HalfCheetah-v5"]
R = {"Hopper-v5": "Hopper", "HalfCheetah-v5": "HalfCheetah", "Ant-v5": "Ant"}
PM = r"\textsc{pets}-min"


def join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def ci(r, d=2, unit="seeds"):
    lo, hi = r["ci95"]
    return (f"${r['mean_diff']:+.{d}f}$, CI $[{lo:+.{d}f}, {hi:+.{d}f}]$, "
            f"{r['n_positive']} of {len(r['seeds'])} {unit} positive")


def ci_low(r, d=1):  # for overestimation, where lower is the good direction: count the seeds that are lower
    lo, hi = r["ci95"]
    n = len(r["seeds"])
    return f"${r['mean_diff']:+.{d}f}$, CI $[{lo:+.{d}f}, {hi:+.{d}f}]$, lower in {n - r['n_positive']} of {n} seeds"


def pending(stage, have, need):
    return rf"\textcolor{{red}}{{[pending: stage {stage}, {have} of {need} runs]}}"


runs4 = load13(load())
runs18 = load18()
have17 = sum((s in runs4.get((e, "pets_l3_agree"), {})) for e in ENVS for s in range(10, 20))
have18 = sum((s in runs18.get((e, m), {})) for e in PLANAR for m in ("single", "pets_min", "l3_agree", "pets_l3_agree")
             for s in range(10, 15))
done17 = all((ro.get(f"F1|{e}") or {}).get("n") == 10 for e in ENVS) and have17 == 30
done18 = all((ro.get(f"{t}|{e}") or {}).get("n") == 5 for t in ("L1", "L2") for e in PLANAR) and have18 == 40


def mean_score(env, m, runs=runs4, seeds=range(10, 20)):
    v = [score(runs[(env, m)][s]) for s in seeds if s in runs.get((env, m), {})]
    return float(np.mean(v)) if v else float("nan")


MEANS = {"BEATS": "the layer adds to the pessimistic ensemble",
         "FAVOURS": "the interval excludes zero but too few seeds are positive to claim a gain",
         "MATCHES": "the layer adds no reward on top of the ensemble",
         "LOSES": "adding the layer lowers the ensemble's reward, a failed test"}


def item(env, r, share=""):
    lo, hi = r["ci95"]
    return (f"{R[env]} (${r['mean_diff']:+.2f}${share}, CI $[{lo:+.2f}, {hi:+.2f}]$, "
            f"{r['n_positive']} of {len(r['seeds'])})")


def grouped(envs, rows, reads, pct=False):
    """One clause per declared reading of F1 or L2, each naming its robots with their numbers."""
    out = []
    for v in ("BEATS", "FAVOURS", "MATCHES", "LOSES"):
        items = [item(e, rows[e], f", {100 * rows[e]['mean_diff'] / abs(mean_score(e, 'pets_min')):.0f}\\%"
                      if pct and v == "BEATS" else "")
                 for e in envs if reads[e] == v]
        if items:
            out.append(f"on {join(items)} {MEANS[v]} (\\emph{{{v.lower()}}})")
    s = "; ".join(out) + "."
    return s[0].upper() + s[1:]


def f2_ok(r):
    n = len(r["seeds"])
    return r["ci95"][1] < 0 and n - r["n_positive"] >= (9 if n == 10 else n)


# Compacted 2026-12-07, after reading stage 18, to fit the page limit: same tests, numbers and declared readings.
macros = {}

# ---------------------------------------------------------------- stage 17
if done17:
    reads = {e: ro[f"F1|{e}"]["reading"] for e in ENVS}
    beats = [R[e] for e in ENVS if reads[e] == "BEATS"]
    loses = [R[e] for e in ENVS if reads[e] == "LOSES"]
    others = [R[e] for e in ENVS if reads[e] != "BEATS"]
    rows = {e: rl[f"{e}|seeds10_19|reward|pets_l3_agree-pets_min"] for e in ENVS}
    r2 = {e: rl[f"{e}|seeds10_19|overestimation|pets_l3_agree-pets_min"] for e in ENVS}
    ok2 = [e for e in ENVS if f2_ok(r2[e])]
    bad2 = [R[e] for e in ENVS if e not in ok2]
    f2 = ""
    if ok2:
        f2 = (f" Optimism also falls (F2) on {join([R[e] for e in ok2])}, by "
              + join([f"${-r2[e]['mean_diff']:.1f}$" for e in ok2]) + ", in at least 9 of 10 seeds.")
    if bad2:
        f2 += f" F2 fails on {join(bad2)}."
    cost = ro.get("F-cost|Hopper-v5") and [ro.get(f"F-cost|{e}", {}).get("pets_l3_agree") for e in ENVS]
    pmc = [ro.get(f"F-cost|{e}", {}).get("pets_min") or float("nan") for e in ENVS]
    body = (r"\paragraph{Adding the layer to the ensemble (stage 17).} " + PM + r" + agreement ranks CEM's 400 "
            r"samples by " + PM + r"'s score and re-scores the best 80 by the minimum of the five raw and five "
            r"projected member returns. F1, declared before any of its code was written, asks it to beat " + PM
            + r" in reward: CI above zero and at least 9 of 10 seeds positive. " + grouped(ENVS, rows, reads, pct=True) + f2
            + (f" Runs are slower, a median of {cost[0]:.0f}, {cost[1]:.0f} and {cost[2]:.0f}\\,min against "
               f"{pmc[0]:.0f}, {pmc[1]:.0f} and {pmc[2]:.0f} (Hopper, HalfCheetah, Ant), measured days apart "
               + r"(Table~\ref{tab:s17}, Appendix~\ref{app:prereg})." if cost and all(cost)
               else r" (Table~\ref{tab:s17}).") + "\n")
    if beats:
        abs17 = (f"Added to that ensemble, the layer raises its reward further on {join(beats)} (at least 9 of 10 "
                 f"seeds)" + (f", but not on {join(others)}." if others else "."))
        concl17 = f"added to that ensemble, the layer raises its reward further on {join(beats)}"
    else:
        abs17 = ("Added to that ensemble, the layer does not raise its reward on any robot by our pre-registered test"
                 + (f", and lowers it on {join(loses)}." if loses else "."))
        concl17 = "added to that ensemble, the layer raises its reward on no robot by our test" + (
            f" and lowers it on {join(loses)}" if loses else "")
    macros.update(SXVIIabs=abs17, SXVIIintro=abs17, SXVIIbody=body, SXVIIconcl=concl17)
else:
    p = pending(17, have17, 30)
    macros.update(SXVIIabs=p, SXVIIintro=p, SXVIIconcl=p,
                  SXVIIbody=r"\paragraph{Adding the layer to the ensemble (stage 17).} " + p + "\n")

# ---------------------------------------------------------------- stage 18
if done18:
    persist = [R[e] for e in PLANAR if ro[f"L1|{e}"]["reading"] == "persists"]
    lowdata = [R[e] for e in PLANAR if ro[f"L1|{e}"]["reading"] != "persists"]
    rows1 = {e: rl[f"{e}|s18_seeds10_14|reward|l3_agree-single"] for e in PLANAR}
    rows2 = {e: rl[f"{e}|s18_seeds10_14|reward|pets_l3_agree-pets_min"] for e in PLANAR}
    reads2 = {e: ro[f"L2|{e}"]["reading"] for e in PLANAR}
    l1 = ""
    if persist:
        l1 += (r" Agreement still earns more than \textsc{single} on "
               + join([item(e, rows1[e]) for e in PLANAR if R[e] in persist]) + ", so the gain persists there (L1).")
    if lowdata:
        l1 += (" On " + join([item(e, rows1[e]) for e in PLANAR if R[e] in lowdata])
               + " the gain over a single model is a low-data effect (L1).")
    flipped = all((ro[f"F1|{e}"]["reading"] == "BEATS") != (reads2[e] == "BEATS") for e in PLANAR)
    body = (r"\paragraph{Three times the data (stage 18).} Declared with stage 17, this stage runs 18 iterations "
            r"instead of 6 (17{,}200 transitions) on Hopper and HalfCheetah, seeds 10--14." + l1
            + " L2 repeats F1, where all five seeds must be positive to beat. " + grouped(PLANAR, rows2, reads2)
            + (" This reverses stage 17 on these two robots." if flipped else "")
            + r" (Figure~\ref{fig:s18}, Table~\ref{tab:s18}.)" + "\n")
    if persist and not lowdata:
        abs18 = "With three times the data the agreement gain over a single model persists on both robots tested"
    elif persist:
        abs18 = (f"With three times the data the agreement gain over a single model persists on {join(persist)} "
                 f"and is a low-data effect on {join(lowdata)}")
    else:
        abs18 = "With three times the data the agreement gain over a single model is a low-data effect"
    b2 = [R[e] for e in PLANAR if ro[f"L2|{e}"]["reading"] == "BEATS"]
    n2 = [R[e] for e in PLANAR if ro[f"L2|{e}"]["reading"] != "BEATS"]
    # Changed 2026-12-07, after reading stage 18: the summary sentence also names the robots where L2 does not hold.
    abs18 += (f", and the ensemble with the layer beats the ensemble alone on {join(b2)}" if b2 else "")
    if n2:
        abs18 += (" but not on " if b2 else ", but the ensemble with the layer does not beat the ensemble alone on ") + join(n2)
    abs18 += "."
    concl18 = "; and " + abs18[0].lower() + abs18[1:-1]
    macros.update(SXVIIIabs=abs18, SXVIIIbody=body, SXVIIIconcl=concl18,
                  SXVIIIrefs=r", Table~\ref{tab:s18} and Figure~\ref{fig:s18}")
else:
    # Declared 2026-12-03 (RESEARCH_NOTES.md): an unfinished stage 18 is reported as unread, not as a result.
    macros.update(SXVIIIabs="", SXVIIIconcl="", SXVIIIrefs="",
                  SXVIIIbody=(r"\paragraph{Three times the data (stage 18).} Declared with stage 17, this stage repeats "
                              r"the protocol with 18 iterations instead of 6 on Hopper and HalfCheetah (seeds 10--14) "
                              r"to ask whether the gains are a low-data effect. It needs 40 runs on our single laptop "
                              f"GPU and {have18} had finished when this version was written, so we read none of its "
                              r"tests here; all of them will be reported when it completes "
                              r"(Appendix~\ref{app:prereg})." + "\n"))

out = ["% generated by make_claims.py from results/readout.json and results/stats_review.json: do not edit"]
out += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
out += [r"\newif\ifSXVIIIdone", r"\SXVIIIdonetrue" if done18 else r"\SXVIIIdonefalse"]
# largest data budget among the results the paper reads: 10k warm-up + 18 (stage 18) or 6 iterations of 400 steps
out += [r"\newcommand{\SXVIIImaxT}{" + ("17{,}200" if done18 else "12{,}400") + "}"]
pathlib.Path("paper/claims_s1718.tex").write_text("\n".join(out) + "\n")

# ---------------------------------------------------------------- main table (seeds 10-19)
ROWS = [("single", r"\textsc{single}"), ("l3", "L3 corrector"), ("l3_critic", "L3 critic"),
        ("l3_agree", "L3 agreement"), ("twin_agree", "2nd-model agreement"),  # stage 19 control: no physics
        ("pets", r"\textsc{pets} (mean)"), ("pets_min", PM),
        ("pets_l3_agree", PM + " + agreement"), ("tdmpc2", "TD-MPC2")]


def cell(env, m, fn, d, sd):
    seeds = [s for s in range(10, 20) if s in runs4.get((env, m), {})]
    if m == "pets_l3_agree" and not done17:
        return r"\textcolor{red}{pending}"
    if not seeds or (m == "tdmpc2" and fn is over):
        return "--"
    v = np.array([fn(runs4[(env, m)][s]) for s in seeds])
    m_ = f"{v.mean():.{d}f}"
    txt = (f"${m_}$" if m_.startswith("-") else m_) + (f" ({v.std(ddof=1):.{d}f})" if sd else "")
    return txt + (r"$^\dagger$" if len(seeds) == 5 else "")


lines = [r"\multicolumn{4}{l}{\emph{Reward per step, mean (std); higher is better}} \\"]
lines += [f"{name} & " + " & ".join(cell(e, m, score, 2, True) for e in ENVS) + r" \\" for m, name in ROWS]
lines += [r"\midrule", r"\multicolumn{4}{l}{\emph{Overestimation; lower is better}} \\"]
lines += [f"{name} & " + " & ".join(cell(e, m, over, 1, False) for e in ENVS) + r" \\" for m, name in ROWS
          if m != "tdmpc2"]
pathlib.Path("paper/tab_main.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- stage 18 curves
if done18:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    STY = {"single": ("#2a78c4", "-", r"single"), "pets_min": ("#c98a00", "-", "PETS-min"),
           "l3_agree": ("#1a9e5c", "-", "agreement"), "pets_l3_agree": ("#5a3fa0", "--", "PETS-min + agreement")}
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.1))
    for ax, e in zip(axes, PLANAR):
        for m, (c, ls, lab) in STY.items():
            cur = np.array([[x["reward_per_step"] for x in runs18[(e, m)][s]["log"]] for s in range(10, 15)])
            it = np.arange(cur.shape[1])
            ax.plot(it, cur.mean(0), color=c, ls=ls, lw=1.5, label=lab)
            ax.fill_between(it, cur.min(0), cur.max(0), color=c, alpha=0.12, lw=0)
        ax.axvline(5, color="0.6", lw=0.8, ls=":")
        ax.set_xticks([0, 5, 11, 17], ["1", "6", "12", "18"])
        ax.set_title(R[e], fontsize=8.5)
        ax.set_xlabel("iteration (400 agent steps each)")
    axes[0].set_ylabel("reward per step")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig("figures/fig_s18_curves.pdf")

print(f"stage 17: {have17}/30 runs, {'complete' if done17 else 'pending'}; "
      f"stage 18: {have18}/40 runs, {'complete' if done18 else 'pending'}")
for k, v in macros.items():
    print(f"\\{k}: {v.strip()}")
print(open("paper/tab_main.tex").read())
