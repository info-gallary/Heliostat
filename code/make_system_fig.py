r"""System overview figure (CPU only): figures/fig_system.pdf. The learned ensemble is drawn as stacked layer
blocks; the physics layer and its three roles in the planner follow. Black and white only: solid black outline = fixed, from the robot model file; grey fill = learned;
dashed outline = data. The colour version is make_system_fig_colour.py."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

plt.rcParams.update({"font.family": "sans-serif", "font.size": 6.6, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
GREEN, GREEN_F, GREEN_D = "#000000", "#ffffff", "#000000"
GREY, GREY_F, GREY_D = "#444444", "#d0d0d0", "#000000"
BLUE, BLUE_F = "#000000", "#ffffff"
RED_D, INK = "#000000", "#000000"

W, Hh = 135.0, 50.0
fig = plt.figure(figsize=(6.75, 6.75 * Hh / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, Hh)
ax.axis("off")


def box(x, y, w, h, fc, ec, lw=1.0, r=1.0, z=2, ls="-"):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z, linestyle=ls))


def arrow(p, q, col=INK, lw=1.0, style="-|>", z=5, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=6.5, color=col, lw=lw, zorder=z,
                                 shrinkA=0, shrinkB=0, linestyle=ls))


def slab(x, yc, h, w=2.0, d=1.5, fc=GREY_F, ec=GREY, z=3):
    """A layer block in the stacked-volume style: front face, top and side."""
    y0, y1 = yc - h / 2, yc + h / 2
    ax.add_patch(Polygon([(x, y0), (x + w, y0), (x + w, y1), (x, y1)], fc=fc, ec=ec, lw=0.6, zorder=z))
    ax.add_patch(Polygon([(x, y1), (x + w, y1), (x + w + d, y1 + d), (x + d, y1 + d)], fc="#f2f2f2", ec=ec, lw=0.6,
                         zorder=z))
    ax.add_patch(Polygon([(x + w, y0), (x + w + d, y0 + d), (x + w + d, y1 + d), (x + w, y1)], fc="#a8a8a8", ec=ec,
                         lw=0.6, zorder=z))


# ---- 1. data in
box(1, 21, 15, 11, BLUE_F, BLUE, ls=(0, (3, 2)))
ax.text(8.5, 26.5, "state $s=(q,v)$\naction $a$", ha="center", va="center", zorder=6, fontsize=5.9)

# ---- 2. learned ensemble as stacked blocks (five members, back to front)
YC = 27.5
for k in range(4, -1, -1):
    ox, oy = 23.5 + 1.3 * k, 1.1 * k
    for j, (h, fc) in enumerate([(9, BLUE_F), (17, GREY_F), (17, GREY_F), (17, GREY_F), (8, BLUE_F)]):
        slab(ox + 4.3 * j, YC + oy - 2.2, h, fc=fc if k == 0 else "#ececec", ec=GREY if k == 0 else "#a0a0a0",
             z=3 + (4 - k))
ax.text(36, 44.0, "learned world model $f_\\theta$", ha="center", va="center", color=GREY_D, fontweight="bold",
        fontsize=6.2)
ax.text(36, 10.6, "ensemble of 5 MLPs,\n3 hidden layers of 200 (SiLU)", ha="center", va="center", color=GREY_D,
        fontsize=5.6)
for j, lab in enumerate(["$s,a$", "200", "200", "200", ""]):
    ax.text(24.5 + 4.3 * j, 15.2 if j in (1, 2, 3) else 19.0, lab, ha="center", va="center", fontsize=5.2,
            color=GREY_D, zorder=12)
arrow((16, 26.5), (23.0, 26.5))
arrow((51.5, 26.5), (58, 26.5))
ax.text(54.7, 28.4, "$\\hat s'$", ha="center", va="center", fontsize=6.2, color=GREY_D)

# ---- 3. the physics layer
box(58, 12.5, 34, 27.5, GREEN_F, GREEN, lw=1.8)
ax.text(75, 37.4, "least-constraint contact layer", ha="center", va="center", color=GREEN_D, fontweight="bold",
        fontsize=6.2)
for i, txt in enumerate(["free motion  $v_{\\rm free}(q,v,a)$", "contact impulses in friction\ncones:  $RE\\beta,\\ \\beta\\geq 0$",
                         "$\\beta^*=\\arg\\min_{\\beta\\geq 0}\\,\\|v_{\\rm free}+RE\\beta-\\hat v'\\|_{M}$\n$v'=v_{\\rm free}+RE\\beta^*$"]):
    y = 29.4 - 7.6 * i
    box(60, y, 30, 6.5, "#ffffff", GREEN, lw=0.7, r=0.7, z=3)
    if i == 2:  # the optimisation step: hatched, as in the key
        ax.add_patch(FancyBboxPatch((60.7, y + 0.7), 28.6, 5.1, boxstyle="round,pad=0.7", fc="none", ec="#9a9a9a",
                                    lw=0, hatch="//////", zorder=3.5))
        ax.text(75, y + 3.25, txt, ha="center", va="center", fontsize=5.5, zorder=6,
                bbox=dict(fc="#ffffff", ec="none", pad=0.6))
        continue
    ax.text(75, y + 3.25, txt, ha="center", va="center", fontsize=5.7, zorder=6)
box(59, 43.6, 32, 5.4, GREEN_F, GREEN, lw=1.4)
ax.text(75, 46.3, "robot model file (MJCF / URDF)", ha="center", va="center", zorder=6, fontsize=5.9)
arrow((75, 43.6), (75, 40.0), col=GREEN_D)
# s, a also feed the layer (action coupling)
ax.plot([8.5, 8.5, 75], [21, 5.4, 5.4], color=INK, lw=1.0, zorder=4, solid_capstyle="round")
arrow((75, 5.4), (75, 12.5))
ax.text(56, 7.0, "the same $s$ and $a$ (action coupling)", ha="center", va="center", fontsize=5.4, color=GREY_D)
arrow((92, 26.5), (99, 26.5))
ax.text(95.4, 28.4, "$s'_P$", ha="center", va="center", fontsize=6.2, color=GREEN_D)

# ---- 4. three roles in the planner
box(99, 5.0, 35.2, 44.2, "#ffffff", GREY_D, lw=1.0)
ax.text(116.6, 46.6, "CEM planner: three roles", ha="center", va="center", fontweight="bold", fontsize=6.2)
ROLES = [("corrector", "every imagined step passes\nthrough the layer", "optimism up on Hopper and Ant", RED_D),
         ("critic", "raw model ranks 400 plans;\nthe layer re-scores the best 80", "optimism down on 3 of 3 robots", GREEN_D),
         ("agreement", "best 80 scored by $\\min(J_{\\rm raw},J_P)$", "optimism down, reward up on 3 of 3;\na 2nd learned model earns as much", GREEN_D)]
for i, (name, how, res, col) in enumerate(ROLES):
    y = 32.0 - 12.9 * i
    box(100.6, y, 32, 11.9, "#ffffff", col, lw=1.6 if name == "agreement" else 0.8, r=0.8, z=3)
    ax.text(102.2, y + 9.9, name, ha="left", va="center", fontweight="bold", color=col, zorder=6, fontsize=6.0)
    two = "\n" in how
    ax.text(102.2, y + (6.6 if two else 7.4), how, ha="left", va="center", fontsize=5.3, zorder=6, linespacing=1.15)
    ax.text(102.2, y + (2.2 if two else 3.2), res, ha="left", va="center", fontsize=5.3, color=col, zorder=6,
            style="italic", linespacing=1.15)

# ---- 5. closing the loop
ax.plot([116.6, 116.6, 36], [5.0, 2.4, 2.4], color=BLUE, lw=1.0, zorder=4, ls=(0, (3, 2)))
arrow((36, 2.4), (36, 7.6), col=BLUE)
ax.text(78, 0.95, "the first action runs on the robot; the new transitions retrain the model", ha="center", va="center",
        fontsize=5.4, color="#000000")

# ---- key (top left)
box(1.5, 44.6, 4.2, 2.6, "#ffffff", "#000000", lw=1.4, r=0.4, z=3)
ax.text(6.6, 45.9, "fixed: robot model file", va="center", fontsize=5.2)
box(1.5, 40.9, 4.2, 2.6, GREY_F, GREY, lw=0.8, r=0.4, z=3)
ax.text(6.6, 42.2, "learned", va="center", fontsize=5.2)
box(1.5, 37.2, 4.2, 2.6, "#ffffff", "#000000", lw=0.8, r=0.4, z=3, ls=(0, (3, 2)))
ax.text(6.6, 38.5, "data", va="center", fontsize=5.2)
ax.add_patch(FancyBboxPatch((1.9, 33.9), 3.4, 1.8, boxstyle="round,pad=0.4", fc="#ffffff", ec="#000000", lw=0.7,
                            hatch="//////", zorder=3))
ax.text(6.6, 34.8, "optimisation (unrolled FISTA)", va="center", fontsize=5.2)

fig.savefig("figures/fig_system.pdf")
fig.savefig("figures/fig_system.png", dpi=200)
print("ok")
