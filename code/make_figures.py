"""Paper figures from saved results (CPU only), and the shared figure style.

Every figure is drawn at its print size (ICML column 3.25 in, text width 6.75 in) so that the
type is 6.5-8 pt on the page, in Arial with TrueType embedding (no Type 3 fonts), with one fixed
colour per physics level across all figures.
"""
import collections
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COL, FULL = 3.25, 6.75  # ICML column and text widths, inches
# Categorical palette, fixed per entity: slots 1-4 of the validated reference palette.
COLOR = {"raw": "#2a78d6", "L1": "#eb6834", "L3": "#1baf7a", "pets": "#eda100"}
TEXT = {"raw": "#1d5bb0", "L1": "#b5461a", "L3": "#0f7d57"}  # darker steps of the same hues, for text
NAME = {"raw": "No physics", "L1": "L1: momentum + cone", "L3": "L3: dynamics + cones"}
INK, MUTED, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ENVS = ["HalfCheetah-v5", "Hopper-v5"]

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",  # sans math whose primes sit correctly (Arial mathtext floats them)
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
    "figure.facecolor": BG, "savefig.facecolor": BG, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def style(ax):
    ax.set_facecolor(BG)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    out = pathlib.Path("figures")
    out.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote figures/{name}.{{png,pdf}}")


def stage5a():
    """Column figure: share of exploited return removed (a) and overestimation (b), L1 against L3."""
    probes = collections.defaultdict(list)
    for f in pathlib.Path("results/stage5a").glob("*.json"):
        r = json.loads(f.read_text())
        probes[r["env"]] += r["probes"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.0), gridspec_kw={"wspace": 0.42})
    x = np.arange(len(ENVS))
    # Panel a: share of the exploited return removed (median, IQR), probes with overestimation > 1.
    ax = axes[0]
    width = 0.36
    for i, lvl in enumerate(["L1", "L3"]):
        med, lo, hi = [], [], []
        for env in ENVS:
            ps = [p for p in probes[env] if p["R_raw"] - p["R_real"] > 1]
            s = np.array([(p["R_raw"] - p[f"R_{lvl}"]) / (p["R_raw"] - p["R_real"]) for p in ps])
            q25, q50, q75 = np.percentile(s, [25, 50, 75])
            med.append(q50), lo.append(q50 - q25), hi.append(q75 - q50)
        xs = x + (i - 0.5) * width
        ax.bar(xs, med, width - 0.04, color=COLOR[lvl], label=NAME[lvl], zorder=2)
        ax.errorbar(xs, med, yerr=[lo, hi], fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=0, zorder=3)
        for xi, m, h in zip(xs, med, hi):
            ax.text(xi, max(m, 0) + h + 0.03, f"{m:.0%}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, [e.replace("-v5", "") for e in ENVS])
    ax.set_ylim(0, 1.35)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("a  Return removed", loc="left", color=INK)
    style(ax)
    # Panel b: mean overestimation of the plan's return, before and after projection.
    ax = axes[1]
    width = 0.27
    for i, lvl in enumerate(["raw", "L1", "L3"]):
        vals = [np.mean([p[f"R_{lvl}"] - p["R_real"] for p in probes[env]]) for env in ENVS]
        xs = x + (i - 1) * width
        ax.bar(xs, vals, width - 0.04, color=COLOR[lvl], label=NAME[lvl], zorder=2)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_xticks(x, [e.replace("-v5", "") for e in ENVS])
    ax.set_ylim(0, 19.5)
    ax.set_ylabel("Imagined $-$ real return", color=MUTED)
    ax.set_title("b  Overestimation", loc="left", color=INK)
    style(ax)
    keys = ["raw", "L1", "L3"]
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[k]) for k in keys]
    fig.legend(handles, [NAME[k] for k in keys], loc="lower center", ncol=3, frameon=False, labelcolor=INK,
               bbox_to_anchor=(0.5, -0.1), handlelength=1.1, handletextpad=0.5, columnspacing=1.0)
    save(fig, "fig_stage5a_share_removed")


def stage5b():
    """Full-width figure. MPC results per seed: reward (top) and overestimation (bottom), one column per
    robot. Colour = physics layer (none, L1 Newton, L3 cone, ensemble); marker = base model (circle:
    black-box single model; square: semi-structured ss model, stage 7)."""
    from analyze4 import load, over, score
    runs = load()
    planar = [("single", "raw", "o", "Single"), ("newton", "L1", "o", "+L1"), ("l3", "L3", "o", "+L3"),
              ("l3_critic", "L3", "D", "critic"), ("ss", "raw", "s", "ss"), ("ss_l3", "L3", "s", "ss+L3"),
              ("pets", "pets", "o", "PETS")]
    spatial = [planar[0], planar[2], planar[3], planar[6]]  # Ant: no Newton layer or ss runs were pre-registered
    envs = [("HalfCheetah-v5", "HalfCheetah", planar), ("Hopper-v5", "Hopper", planar),
            ("Ant-v5", "Ant (3D, L3-end)", spatial)]
    fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.1),
                             gridspec_kw={"hspace": 0.5, "wspace": 0.3, "width_ratios": [7, 7, 4.3]})
    rng = np.random.default_rng(0)
    for col, (env, title, methods) in enumerate(envs):
        for row, (fn, label) in enumerate([(score, "Reward per step\n(last 2 iterations)"),
                                           (over, "Imagined $-$ real return")]):
            ax = axes[row, col]
            names = []
            for i, (m, key, marker, name) in enumerate(methods):
                names.append(name)
                # The pre-registered seeds 10-14 only, as in Table 3 (seeds 15-19 are in the ten-seed table).
                vals = [fn(r) for s, r in runs.get((env, m), {}).items() if 10 <= s <= 14]
                if not vals:
                    ax.text(i, 0.5, "pending", transform=ax.get_xaxis_transform(), ha="center", fontsize=6,
                            color=MUTED, rotation=90, va="center")
                    continue
                xj = i - 0.06 + rng.uniform(-0.07, 0.07, len(vals))
                ax.scatter(xj, vals, s=11, color=COLOR[key], marker=marker, edgecolor=BG, linewidth=0.5, zorder=3)
                mean = float(np.mean(vals))
                ax.hlines(mean, i - 0.2, i + 0.1, color=INK, linewidth=1.3, zorder=4)
                ax.text(i + 0.13, mean, f"{mean:.2f}" if row == 0 else f"{mean:.1f}", va="center", fontsize=5.4,
                        color=INK, bbox=dict(boxstyle="square,pad=0.05", fc=BG, ec="none", alpha=0.85), zorder=5)
                if len(vals) < 5:  # partial group while runs are in progress
                    ax.text(i, 0.98, f"n={len(vals)}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                            fontsize=5.5, color=MUTED)
            ax.set_xticks(range(len(methods)), names, fontsize=6.8)
            ax.set_xlim(-0.5, len(methods) - 0.25)
            if col == 0:
                ax.set_ylabel(label, color=MUTED)
            if row == 0:
                ax.set_title(title, loc="left", color=INK)
            if row == 1:
                ax.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
            style(ax)
    save(fig, "fig_stage5b_mpc")


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["stage5a", "stage5b"]:
        globals()[name]()
