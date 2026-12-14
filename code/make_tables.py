"""Write the paired-comparison table bodies straight from results/stats_review.json (run analyze_stats.py first):
paper/tab_paired.tex (seeds 10-14, pre-registered), paper/tab_paired10.tex (seeds 10-19, declared extension) and
paper/tab_extra10.tex (critic, stage 12b, and agreement scoring, stage 14, on seeds 10-19). CPU only.
Rows whose comparison has no data yet are skipped."""
import json

import numpy as np

rl = json.load(open("results/stats_review.json"))["rl"]
ROBOT = {"Hopper-v5": "Hopper", "HalfCheetah-v5": "HalfCheetah", "Ant-v5": "Ant"}
NAME = {"l3_critic": "critic", "l3_agree": "agreement", "l3": "L3", "single": r"\textsc{single}",
        "pets": r"\textsc{pets}", "ss": r"\textsc{ss}", "ss_l3": r"\textsc{ss}+L3",
        "pets_min": r"\textsc{pets}-min", "l3m12_agree": r"agreement, mass $\times 1.2$",
        "l3mr_agree": "agreement, random mass", "tdmpc2": "TD-MPC2",
        "pets_l3_agree": r"\textsc{pets}-min + agreement", "twin_agree": "2nd-model agreement"}
H, C = "Hopper-v5", "HalfCheetah-v5"
POST_HOC = {("l3", "ss_l3")}
TABLES = {
    "tab_paired": ("seeds10_14", {
        "reward": [(H, "l3", "single"), (H, "ss_l3", "ss"), (H, "l3", "ss"), (H, "l3", "pets"), (H, "ss", "single"),
                   (C, "l3", "single"), (C, "l3", "pets")],
        "overestimation": [(H, "l3", "single"), (H, "ss_l3", "ss"), (H, "l3", "ss_l3"), (C, "l3", "single")]}),
    "tab_paired10": ("seeds10_19", {
        "reward": [(H, "l3", "single"), (H, "ss_l3", "ss"), (H, "l3", "ss"), (H, "l3", "pets"), (H, "ss", "single"),
                   (C, "l3", "single"), (C, "ss", "single"), (C, "l3", "ss"), (C, "ss_l3", "ss"), (C, "l3", "pets")],
        "overestimation": [(H, "l3", "single"), (H, "ss_l3", "ss"), (H, "l3", "ss_l3"), (C, "l3", "single"),
                           (C, "ss_l3", "ss")]}),
    "tab_extra10": ("seeds10_19", {
        "reward": [(e, a, b) for a, b in [("l3_critic", "single"), ("l3_critic", "pets"), ("l3_critic", "l3"),
                                          ("l3_agree", "single"), ("l3_agree", "l3_critic"), ("l3_agree", "pets")]
                   for e in ROBOT],
        "overestimation": [(e, a, b) for a, b in [("l3_critic", "single"), ("l3_critic", "l3"),
                                                  ("l3_agree", "single"), ("l3_agree", "l3_critic")]
                           for e in ROBOT]}),
    # stage 15: physics agreement vs a pessimistic five-model ensemble (seeds 10-19)
    "tab_s15": ("seeds10_19", {
        "reward": [(e, a, b) for a, b in [("l3_agree", "pets_min"), ("pets_min", "single")] for e in ROBOT],
        "overestimation": [(e, a, b) for a, b in [("l3_agree", "pets_min"), ("pets_min", "single")] for e in ROBOT]}),
    # stage 16: agreement scoring with a wrong robot model (seeds 10-14)
    "tab_s16": ("seeds10_14", {
        "reward": [(e, a, b) for a in ("l3m12_agree", "l3mr_agree") for b in ("single", "l3_agree") for e in (H, C)],
        "overestimation": [(e, a, b) for a in ("l3m12_agree", "l3mr_agree") for b in ("single", "l3_agree")
                           for e in (H, C)]}),
    # stage 13: TD-MPC2 at the same 12,400-step budget (seeds 10-14, reward only)
    "tab_s13": ("seeds10_14", {
        "reward": [(e, a, "tdmpc2") for e in ROBOT for a in ("l3", "single", "l3_agree")],
        "overestimation": []}),
    # stage 17: ensemble plus layer agreement vs the pessimistic ensemble (seeds 10-19)
    "tab_s17": ("seeds10_19", {
        "reward": [(e, "pets_l3_agree", b) for b in ("pets_min", "l3_agree") for e in ROBOT],
        "overestimation": [(e, "pets_l3_agree", "pets_min") for e in ROBOT]}),
    # stage 18: three times the data (Hopper, HalfCheetah; seeds 10-14)
    "tab_s18": ("s18_seeds10_14", {
        "reward": [(e, a, b) for a, b in [("l3_agree", "single"), ("pets_l3_agree", "pets_min"), ("pets_min", "single"),
                                          ("l3_agree", "pets_min")] for e in (H, C)],
        "overestimation": [(e, a, b) for a, b in [("l3_agree", "single"), ("pets_l3_agree", "pets_min")]
                           for e in (H, C)]}),
    # stage 19: the physics layer against a second learned model as the second evaluator (seeds 10-19), S1-S3
    "tab_s19": ("seeds10_19", {
        "reward": [(e, a, b) for a, b in [("l3_agree", "twin_agree"), ("twin_agree", "single")] for e in ROBOT],
        "overestimation": [(e, a, b) for a, b in [("l3_agree", "twin_agree"), ("twin_agree", "single")]
                           for e in ROBOT]}),
}


def p_exact(p):  # five-seed p-values are multiples of 1/32: print them exactly (0.0625, 0.375, 0.1875, 1.0)
    s = f"{p:.5f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def p2(p):  # two significant digits (0.0020, 0.021, 0.11, 1.0); exact 1/16 kept
    if abs(p - 0.0625) < 1e-9:
        return "0.0625"
    return f"{p:.{max(1, 1 - int(np.floor(np.log10(p))))}f}"


def num(x, d=3):
    return f"${x:+.{d}f}$"


for fname, (label, rows) in TABLES.items():
    lines = []
    for metric, title in [("reward", "Reward per step"), ("overestimation", "Overestimation")]:
        body = []
        for env, a, b in rows[metric]:
            r = rl.get(f"{env}|{label}|{metric}|{a}-{b}")
            if r is None:
                continue
            fmt = p_exact if len(r["seeds"]) <= 5 else p2
            lo, hi = r["ci95"]
            tag = " (post hoc)" if (a, b) in POST_HOC else ""
            body.append(f"{ROBOT[env]} & {NAME[a]} $-$ {NAME[b]}{tag} & {num(r['mean_diff'])} & "
                        f"$[{lo:+.3f}, {hi:+.3f}]$ & {r['n_positive']}/{len(r['seeds'])} & "
                        f"{fmt(r['sign_p'])} & {fmt(r['wilcoxon_p'])} \\\\")
        if body:
            lines += [rf"\multicolumn{{7}}{{l}}{{\emph{{{title}}}}} \\"] + body
    open(f"paper/{fname}.tex", "w").write("\n".join(lines) + "\n")
    print(f"== {fname}\n" + "\n".join(lines))
