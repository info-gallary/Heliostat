"""Paper visuals built on MuJoCo renders and the robot model files (CPU only: mujoco, numpy,
matplotlib; never torch, so it can run beside a training job).

  fig_teaser       figure 1: what a learned model claims, what a conservation law lets through,
                   and what the action-coupled layer keeps (full width)
  fig_reachable    the set of next velocities each level of physics allows, for a real Hopper state
                   (full width)
  fig_architecture the least-constraint layer as a block diagram (one column)
  fig_ant3d        the 3D Ant with its contact candidates, friction pyramids and impulse slots (one column)

Every figure is drawn at its print size (column 3.25 in, text width 6.75 in) with the shared style
of make_figures.py, so on the page the type is 6-8 pt Arial with embedded TrueType fonts. Captions
live in the paper, not in the images.

Usage: python make_visuals.py [check|fig_ant3d|fig_reachable|fig_teaser|fig_architecture ...]
"""
import copy
import sys

import gymnasium as gym
import matplotlib
import mujoco
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from make_figures import BG, COL, COLOR, FULL, GRID, INK, MUTED, TEXT, save  # noqa: E402  (also sets rcParams)

RED = "#c0392b"


# ----------------------------------------------------------------------------- rendering
class Shot:
    """One rendered frame plus the camera that made it, so world points can be drawn on it."""

    def __init__(self, env_name, width=1400, height=900, azimuth=140, elevation=-22, distance=3.0,
                 lookat=None, settle=0, seed=0, action=None, lookat_dz=0.0):
        self.env = gym.make(env_name)
        self.env.reset(seed=seed)
        self.m, self.d = self.env.unwrapped.model, self.env.unwrapped.data
        for _ in range(settle):  # zero torque: the robot settles on its feet
            self.env.step(np.zeros(self.m.nu))
        if action is not None:
            self.env.step(action)
        mujoco.mj_forward(self.m, self.d)
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = max(width, 1600), max(height, 1200)
        self.W, self.H = width, height
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = self.d.xpos[1] if lookat is None else lookat
        self.cam.lookat[2] += lookat_dz
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.render()

    def render(self):
        r = mujoco.Renderer(self.m, self.H, self.W)
        r.update_scene(self.d, self.cam)
        self.img = r.render().copy()
        gl = r.scene.camera
        self.pos = 0.5 * (np.array(gl[0].pos) + np.array(gl[1].pos))
        self.fwd = np.array(gl[0].forward) / np.linalg.norm(gl[0].forward)
        self.up = np.array(gl[0].up) / np.linalg.norm(gl[0].up)
        self.right = np.cross(self.fwd, self.up)
        self.fovy = np.deg2rad(self.m.vis.global_.fovy)
        r.close()  # a second live renderer in the same process renders black

    def project(self, pts):
        """World points (..., 3) -> pixel coordinates (..., 2), origin top-left."""
        pts = np.asarray(pts, dtype=float)
        dlt = pts - self.pos
        z = dlt @ self.fwd
        x = dlt @ self.right
        y = dlt @ self.up
        t = np.tan(self.fovy / 2)
        u = (x / z) / (t * self.W / self.H)
        v = (y / z) / t
        return np.stack([(u + 1) / 2 * self.W, (1 - v) / 2 * self.H], -1)

    def geom_points(self):
        """Candidate contact points as the layer defines them: sphere centres and capsule end
        spheres, each dropped by its radius. Returns (points, radii)."""
        pts, rad = [], []
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] == 0:
                continue
            typ, size = self.m.geom_type[g], self.m.geom_size[g]
            c, R = self.d.geom_xpos[g], self.d.geom_xmat[g].reshape(3, 3)
            if typ == mujoco.mjtGeom.mjGEOM_SPHERE:
                pts.append(c), rad.append(size[0])
            elif typ == mujoco.mjtGeom.mjGEOM_CAPSULE:
                for s in (-1, 1):
                    pts.append(c + s * size[1] * R[:, 2]), rad.append(size[0])
        pts, rad = np.array(pts), np.array(rad)
        return pts - np.stack([np.zeros_like(rad), np.zeros_like(rad), rad], -1), rad


def image_axes(fig, shot, rect, crop=None):
    """The rendered frame in an axes at `rect`; crop = (x0, x1, y0, y1) in pixels."""
    ax = fig.add_axes(rect)
    ax.imshow(shot.img, interpolation="lanczos")
    x0, x1, y0, y1 = crop or (0, shot.W, 0, shot.H)
    ax.set_xlim(x0, x1), ax.set_ylim(y1, y0)
    ax.axis("off")
    return ax


def pyramid(ax, shot, apex, mu, h, color, alpha=0.35, lw=0.6):
    """Friction pyramid at a contact: edges z +- mu x, z +- mu y, drawn as four translucent faces."""
    edges = [np.array([s * mu, 0, 1.0]) for s in (1, -1)] + [np.array([0, s * mu, 1.0]) for s in (1, -1)]
    corners = [apex + h * e / np.linalg.norm(e) for e in edges]
    base = [corners[i] for i in (0, 2, 1, 3)]  # go round the base
    for i in range(4):
        tri = shot.project([apex, base[i], base[(i + 1) % 4]])
        ax.add_patch(Polygon(tri, closed=True, facecolor=color, edgecolor=color, alpha=alpha, lw=lw))
    ring = shot.project(base + [base[0]])
    ax.plot(ring[:, 0], ring[:, 1], color=color, lw=lw, alpha=0.9)


def arrow(ax, p, q, color, lw=1.4, style="-|>", ls="-", ms=8, alpha=1.0, z=5):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls, alpha=alpha,
                        zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)
    return a


def label(ax, xy, text, color=INK, size=6.5, ha="left", va="center", box=True, weight="normal"):
    bb = dict(boxstyle="round,pad=0.22", fc=BG, ec="none", alpha=0.88) if box else None
    ax.text(xy[0], xy[1], text, color=color, fontsize=size, ha=ha, va=va, bbox=bb, zorder=6, weight=weight,
            linespacing=1.15)


# ----------------------------------------------------------------------------- figures
def check():
    """Projection check: a marker on each candidate point, viewed by eye."""
    shot = Shot("Ant-v5", settle=60, azimuth=135, elevation=-24, distance=2.6)
    fig = plt.figure(figsize=(7, 4.5))
    ax = image_axes(fig, shot, (0, 0, 1, 1))
    pts, rad = shot.geom_points()
    px = shot.project(pts)
    ax.scatter(px[:, 0], px[:, 1], s=18, c=COLOR["L3"], edgecolor="white", lw=0.6, zorder=4)
    fig.savefig("figures/_check_projection.png", dpi=150)
    print("candidates", len(pts), "torso z", shot.d.xpos[1][2])


def result_panel(fig, x0, w, H, img_h):
    """Panel d of figure 1: the layer used as a corrector or as a critic, each paired by seed with the
    single model (mean difference, 95% bootstrap CI over seeds), read from results/stats_review.json
    (analyze_stats.py, seeds10_19 block: every seed in 10-19 that both runs have)."""
    import json
    rl = json.load(open("results/stats_review.json"))["rl"]
    robots = [("HalfCheetah-v5", "HalfCheetah"), ("Hopper-v5", "Hopper"), ("Ant-v5", "Ant")]
    roles = [("l3", "corrector", "o"), ("l3_critic", "critic", "D"), ("l3_agree", "agreement", "^"),
             ("twin_agree", "2nd model", "s")]  # stage 19 control: no physics layer, drawn in black
    roles = [r for r in roles if all(f"{e}|seeds10_19|reward|{r[0]}-single" in rl for e, _ in robots)]
    offs = {2: [0.17, -0.17], 3: [0.26, 0.0, -0.26], 4: [0.30, 0.10, -0.10, -0.30]}[len(roles)]
    filled = lambda role: role != "corrector"
    hue = lambda role: INK if role == "2nd model" else COLOR["L3"]
    lab_w, gap = 0.47, 0.13  # inches: robot names, space between the two charts
    aw = (w - lab_w - gap) / 2
    bottom, top = 0.30, img_h - 0.02  # inches: x tick labels and legend below, chart titles above
    fig.text(x0 / FULL, (img_h + 0.035) / H, "d  Layer roles and a control", fontsize=7.5, color=INK, va="bottom")
    counts = {}
    for k, (metric, name, ticks, fmt) in enumerate([
            ("reward", "Reward", [0, 0.3], "{:+.1f}"), ("overestimation", "Optimism", [-10, 0, 10], "{:+.0f}")]):
        ax = fig.add_axes(((x0 + lab_w + k * (aw + gap)) / FULL, bottom / H, aw / FULL, (top - bottom - 0.16) / H))
        ax.set_facecolor(BG)
        ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
        for i, (env, _) in enumerate(robots):
            for j, (m, role, marker) in enumerate(roles):
                r = rl[f"{env}|seeds10_19|{metric}|{m}-single"]
                counts[(env, m)] = len(r["seeds"])
                y = 2 - i + offs[j]
                lo, hi = r["ci95"]
                ax.hlines(y, lo, hi, color=hue(role), lw=1.0, zorder=2)
                ax.scatter([r["mean_diff"]], [y], s=16 if marker == "^" else 11 if marker == "s" else 13,
                           marker=marker, zorder=3, linewidth=0.9, facecolor=hue(role) if filled(role) else BG,
                           edgecolor=hue(role))
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0], [n for _, n in robots] if k == 0 else [])
        ax.set_xticks(ticks, ["0" if t == 0 else fmt.format(t).replace("-", "−") for t in ticks])
        ax.tick_params(axis="both", labelsize=6.2, length=0, colors=MUTED, labelcolor=INK, pad=1.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.spines["bottom"].set_linewidth(0.6)
        ax.set_title(f"{name}\nvs. single", fontsize=6.4, color=INK, pad=2, linespacing=1.0)
        ax.xaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        lim = max(abs(v) for env, _ in robots for m, _, _ in roles
                  for v in rl[f"{env}|seeds10_19|{metric}|{m}-single"]["ci95"])
        ax.set_xlim(-1.08 * lim if metric == "overestimation" else -0.12, 1.08 * lim)
    handles = [plt.Line2D([], [], ls="none", marker=mk, ms=3.6, mew=0.9, mec=hue(role),
                          mfc=hue(role) if filled(role) else BG) for _, role, mk in roles]
    four = len(roles) == 4  # four entries span the whole panel, with tighter spacing
    fig.legend(handles, [role for _, role, _ in roles], loc="lower left", ncol=len(roles), frameon=False,
               fontsize=6.2 if len(roles) == 2 else 5.5 if four else 5.8,
               bbox_to_anchor=((x0 + (0.0 if four else lab_w - 0.1)) / FULL, -0.02),
               handletextpad=0.1 if four else 0.2, columnspacing=0.6 if four else 0.9, labelcolor=INK)
    print("panel d seeds per comparison:", {f"{e.split('-')[0]} {m}": n for (e, m), n in counts.items()})


def fig_teaser():
    """Figure 1 (full width). Same Hopper state, three claims about the next step (a-c), and what the
    action-coupled layer does to MPC when used as a corrector or as a critic (d)."""
    shot = Shot("Hopper-v5", azimuth=90, elevation=-8, distance=2.9, lookat=[0.4, 0, 0.9], seed=0,
                width=900, height=760)
    m, d = shot.m, shot.d
    crop = (60, 900, 30, 760)  # trim the empty sky on the left and top
    foot = shot.geom_points()[0]
    foot = foot[np.argmin(foot[:, 2])]
    torso = d.xpos[1].copy()
    mu = float(m.geom_friction[1, 0])
    e1, e2 = (np.array([s * mu, 0, 1.0]) / np.sqrt(1 + mu * mu) for s in (1, -1))
    w_img = (crop[1] - crop[0]) / (crop[3] - crop[2])
    H, img_h, gap, d_w = 1.62, 1.42, 0.05, 1.6  # inches: figure height, render height, gap, panel d width
    img_w = img_h * w_img
    fig = plt.figure(figsize=(FULL, H))
    titles = ["a  A learned model's claim", "b  Conservation (L1): passes", "c  Action-coupled (L3): projected"]
    pt, pf = shot.project(torso), shot.project(foot)
    launch = shot.project(torso + np.array([0.42, 0, 0.48]))
    real = shot.project(torso + np.array([0.14, 0, -0.07]))
    result_panel(fig, FULL - d_w, d_w, H, img_h)

    def lab(*a, **k):  # labels on the renders, one size smaller than in the other figures
        label(*a, size=6.0, **k)

    for i, t in enumerate(titles):
        ax = image_axes(fig, shot, (i * (img_w + gap) / FULL, 0.0, img_w / FULL, img_h / H), crop)
        ax.set_title(t, loc="left", fontsize=7.2, color=INK, pad=3)
        if i == 0:
            arrow(ax, pt, launch, RED, lw=1.8, ms=10)
            lab(ax, launch + [16, 14], "imagined: up and\nforward (alive bonus\n+ speed reward)", color=RED,
                  va="top")
            arrow(ax, pt, real, INK, lw=1.2, ms=8, ls="--")
            lab(ax, real + [14, 42], "what really happens", va="top")
        elif i == 1:
            # Momentum cone at the body: the launch lies inside it, so the law lets it through.
            for e in (e1, e2):
                arrow(ax, pt, shot.project(torso + 0.75 * e), COLOR["L1"], lw=0.9, ms=6, alpha=0.9)
            poly = shot.project([torso, torso + 0.75 * e1, torso + 0.75 * e2])
            ax.add_patch(Polygon(poly, closed=True, facecolor=COLOR["L1"], alpha=0.18, edgecolor="none"))
            arrow(ax, pt, launch, RED, lw=1.8, ms=10)
            lab(ax, launch + [-75, 60], "inside the cone: another\naction could do it", color=TEXT["L1"],
                  va="top")
            lab(ax, (crop[0] + 20, crop[3] - 22), "momentum change in the friction cone,\n"
                                                     "true for every action", color=TEXT["L1"], va="bottom")
        else:
            vf = shot.project(torso + np.array([0.20, 0, -0.26]))
            arrow(ax, pt, vf, COLOR["L3"], lw=1.6, ms=9)
            lab(ax, vf + [16, 6], "free motion under the\ncommanded torques", color=TEXT["L3"])
            for e in (e1, e2):
                arrow(ax, pf, shot.project(foot + 0.34 * e), COLOR["L3"], lw=0.9, ms=6)
            poly = shot.project([foot, foot + 0.34 * e1, foot + 0.34 * e2])
            ax.add_patch(Polygon(poly, closed=True, facecolor=COLOR["L3"], alpha=0.22, edgecolor="none"))
            lab(ax, pf + [70, -60], "contact impulse: at the\nfoot, in the cone, pushing", color=TEXT["L3"])
            arrow(ax, pt, launch, RED, lw=1.0, ms=7, alpha=0.4)
            proj = shot.project(torso + np.array([0.24, 0, 0.0]))
            arrow(ax, launch, proj, INK, lw=0.9, ms=6, ls=":")
            arrow(ax, pt, proj, INK, lw=1.8, ms=10)
            lab(ax, proj + [16, -40], "nearest reachable\nnext state", va="bottom")
    save(fig, "fig_teaser")


def hopper_system(shot, action):
    """Everything needed to draw the reachable set of a real Hopper step: the free motion under the
    corner actions, the real next velocity, and the contact impulse columns (numpy via MuJoCo)."""
    m = shot.m
    d0 = mujoco.MjData(m)
    d0.qpos[:], d0.qvel[:] = shot.d.qpos, shot.d.qvel
    mujoco.mj_forward(m, d0)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d0, M)
    Minv = np.linalg.inv(M)
    # Contact columns at the lowest candidate points (planar cone: two edges per point).
    pts, rad = shot.geom_points()
    order = np.argsort(pts[:, 2])[:4]
    mu = float(m.geom_friction[1, 0])
    cols = []
    jacp = np.zeros((3, m.nv))
    geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0]
    cand_body = []
    for g in geoms:
        typ = m.geom_type[g]
        n = 1 if typ == mujoco.mjtGeom.mjGEOM_SPHERE else 2 if typ == mujoco.mjtGeom.mjGEOM_CAPSULE else 0
        cand_body += [m.geom_bodyid[g]] * n
    for i in order:
        mujoco.mj_jac(m, d0, jacp, None, pts[i] + np.array([0, 0, rad[i]]), cand_body[i])
        for s in (1, -1):
            e = np.array([s * mu, 0, 1.0]) / np.sqrt(1 + mu * mu)
            cols.append(Minv @ (jacp.T @ e))
    cols = np.array(cols)  # (8, nv): velocity change per unit impulse along each cone edge
    # Free motion (constraints off) for the real action and the corners of the action box.
    m2 = copy.deepcopy(m)
    m2.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONSTRAINT
    d2 = mujoco.MjData(m2)

    def free(a):
        d2.qpos[:], d2.qvel[:], d2.ctrl[:] = shot.d.qpos, shot.d.qvel, a
        mujoco.mj_step(m2, d2, nstep=shot.env.unwrapped.frame_skip)
        return d2.qvel.copy()

    corners = np.array([free(np.array(c)) for c in np.array(np.meshgrid(*[[-1, 1]] * m.nu)).reshape(m.nu, -1).T])
    v_free = free(action)
    d3 = mujoco.MjData(m)
    d3.qpos[:], d3.qvel[:], d3.ctrl[:] = shot.d.qpos, shot.d.qvel, action
    mujoco.mj_step(m, d3, nstep=shot.env.unwrapped.frame_skip)
    return dict(v=shot.d.qvel.copy(), v_free=v_free, v_real=d3.qvel.copy(), corners=corners, cols=cols, mu=mu,
                pts=pts[order])


def fig_reachable():
    """Full width. Next-velocity sets for one real Hopper transition, in (base vx, base vz, torso rate).
    L1 (momentum + friction cone) constrains only the translation of the body and says nothing about
    the action or the rotation: a prism, unbounded along the torso rate. L3 pins the apex to the
    free motion under the commanded torques and leaves a thin fan of contact impulses. The real next
    velocity sits in that fan. The middle set is L3 with the action unknown (any torque in the box):
    the action is what makes the set small."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(3)
    shot = Shot("Hopper-v5", azimuth=90, elevation=-10, distance=1.9, lookat=[0, 0, 0.75], seed=0,
                width=900, height=900)
    for _ in range(12):  # a state in which the foot is on the ground and the body is moving
        shot.env.step(rng.uniform(-1, 1, shot.m.nu))
    mujoco.mj_forward(shot.m, shot.d)
    shot.render()
    action = rng.uniform(-1, 1, shot.m.nu)
    S = hopper_system(shot, action)
    P = lambda v: np.array([v[0], v[1], v[2]])  # base vx, base vz, torso angular rate
    h = shot.m.opt.timestep * shot.env.unwrapped.frame_skip
    scale = 0.9  # impulse magnitude shown for the cone rays (m/s of base velocity change)
    rays = np.array([P(c) for c in S["cols"]])
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True) * scale
    v0, apex, vr = P(S["v"]), P(S["v_free"]), P(S["v_real"])
    apexes = np.array([P(c) for c in S["corners"]])
    allpts = np.concatenate([[v0, apex, vr], apexes, apex + rays, apexes.mean(0) + rays])
    lo, hi = allpts.min(0) - 0.15, allpts.max(0) + 0.15
    lo[2], hi[2] = min(lo[2], v0[2] - 1.2), max(hi[2], v0[2] + 1.2)
    mu = S["mu"]
    e1, e2 = (np.array([s * mu, 0, 1.0]) / np.sqrt(1 + mu * mu) for s in (1, -1))

    def hull(ax, pts, color, alpha):
        hl = ConvexHull(pts)
        ax.add_collection3d(Poly3DCollection([pts[s] for s in hl.simplices], facecolor=color, alpha=alpha,
                                             edgecolor="none"))

    fig = plt.figure(figsize=(FULL, 1.95))
    a_w = 0.205
    panels = [("b  L1: momentum in the cone", "L1"), ("c  L3, action unknown", "L2"),
              ("d  L3, this action", "L3")]
    pw = (1 - a_w) / 3
    for i, (title, kind) in enumerate(panels):
        ax = fig.add_axes((a_w + i * pw - 0.01, -0.02, pw + 0.02, 1.02), projection="3d")
        if kind == "L1":
            # Momentum change (gravity removed) in the cone; rotation unconstrained: a prism along the z axis.
            a0 = v0 + np.array([0, -9.81 * h, 0])
            big = 3.0
            faces = []
            for z in (lo[2], hi[2]):
                faces.append([np.array([a0[0], a0[1], z]), np.array([a0[0] + big * e1[0], a0[1] + big * e1[2], z]),
                              np.array([a0[0] + big * e2[0], a0[1] + big * e2[2], z])])
            for e in (e1, e2):
                faces.append([np.array([a0[0], a0[1], lo[2]]), np.array([a0[0] + big * e[0], a0[1] + big * e[2], lo[2]]),
                              np.array([a0[0] + big * e[0], a0[1] + big * e[2], hi[2]]), np.array([a0[0], a0[1], hi[2]])])
            ax.add_collection3d(Poly3DCollection(faces, facecolor=COLOR["L1"], alpha=0.2, edgecolor=COLOR["L1"],
                                                 lw=0.4))
            ax.text(a0[0] - 0.05, a0[1] + 0.35, hi[2] - 0.15, "unbounded in\nrotation", fontsize=6,
                    color=TEXT["L1"])
        elif kind == "L2":
            hull(ax, np.concatenate([apexes] + [apexes + r for r in rays]), "#8a8985", 0.22)
            ax.scatter(apexes[:, 0], apexes[:, 1], apexes[:, 2], s=3, c="#6f6e6a", depthshade=False)
            ax.text(apexes[:, 0].min() - 0.05, apexes[:, 1].max() + 0.1, apexes[:, 2].max() + 0.15,
                    "8 corner\nactions", fontsize=6, color="#55544f")
        else:
            hull(ax, np.concatenate([[apex], apex + rays]), COLOR["L3"], 0.4)
            for r in rays:
                ax.plot(*zip(apex, apex + r), color=COLOR["L3"], lw=0.5, alpha=0.9)
            ax.scatter(*apex, s=14, c=COLOR["L3"], edgecolor="white", lw=0.4, depthshade=False)
            ax.text(*(apex + [0.02, -0.3, -0.45]), "$v_{\\mathrm{free}}(q,v,a)$", fontsize=6.5, color=TEXT["L3"])
        ax.scatter(*v0, s=10, facecolor="white", edgecolor=INK, lw=0.7, depthshade=False)
        ax.scatter(*vr, s=30, marker="*", c=INK, lw=0, depthshade=False)
        ax.text(*(v0 + [0.02, 0.04, 0.18]), "$v$", fontsize=6.5, color=INK)
        ax.text(*(vr + [0.03, 0.05, -0.38]), "real $v'$", fontsize=6.5, color=INK, weight="bold")
        ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_zlim(lo[2], hi[2])
        ax.set_xlabel("base $v_x$", fontsize=6, color=MUTED, labelpad=-9)
        ax.set_ylabel("base $v_z$", fontsize=6, color=MUTED, labelpad=-9)
        ax.set_zlabel("", fontsize=6, color=MUTED, labelpad=-7)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
            axis._axinfo["grid"]["color"] = GRID
            axis._axinfo["grid"]["linewidth"] = 0.4
            axis.line.set_linewidth(0.5)
        ax.tick_params(labelsize=5, colors=MUTED, pad=-4)
        if kind != "L3":
            ax.set_zticklabels([])
        ax.view_init(elev=16, azim=-58)
        ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
        ax.set_box_aspect(None, zoom=0.92)
        fig.text(a_w + i * pw + 0.012, 0.93, title, fontsize=7.5, color=INK, ha="left", va="baseline")
    # Left: the state itself, with the cone edges at the two lowest candidate points.
    axs = image_axes(fig, shot, (0.0, 0.0, a_w - 0.012, 0.9), crop=(150, 750, 60, 900))
    for p in S["pts"][:2]:
        px = shot.project(p)
        axs.scatter(*px, s=10, c=COLOR["L3"], edgecolor="white", lw=0.4, zorder=5)
        for e in (e1, e2):
            arrow(axs, px, shot.project(p + 0.2 * e), COLOR["L3"], lw=0.9, ms=5)
    fig.text(0.0, 0.93, "a  Hopper, a real state", fontsize=7.5, color=INK, ha="left", va="baseline")
    # The z label as figure text: matplotlib places a 3D z label unreliably at this size.
    fig.text(1.022, 0.5, "torso rate (rad/s)", fontsize=6, color=MUTED, rotation=90, ha="left", va="center")
    fig.text(a_w + 0.5 * (1 - a_w), 0.005, "base velocities in m/s; same axes in b-d", fontsize=6, color=MUTED,
             ha="center", va="bottom")
    save(fig, "fig_reachable")


def fig_architecture():
    """One column. The layer as a block diagram: known physics green, learned grey, data blue."""
    fig, ax = plt.subplots(figsize=(COL, 3.05))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.axis("off")
    K, L, D = COLOR["L3"], "#8a8985", COLOR["raw"]

    def box(x, y, w, h, text, color, size=6.5, lw=0.8, alpha=0.16):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8",
                                    facecolor=color, edgecolor="none", alpha=alpha))
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.8",
                                    facecolor="none", edgecolor=color, lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.2)

    def arr(p, q, color=INK, lw=0.8, txt=None, dx=1.2, ha="left"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw,
                                     shrinkA=0, shrinkB=0))
        if txt:
            ax.text((p[0] + q[0]) / 2 + dx, (p[1] + q[1]) / 2, txt, fontsize=6, color=MUTED, va="center", ha=ha)

    # Row 1: inputs.
    box(2, 87, 40, 10, "state $s=(q,v)$, action $a$", D)
    box(54, 87, 44, 10, "robot model file (MJCF / URDF)", K)
    # Row 2: the learned part and the known body.
    box(2, 64, 40, 13, "learned world model\n$f_\\theta(s,a)\\rightarrow\\hat{s}'$ (any)", L)
    box(54, 64, 44, 13, "rigid-body model, closed form\n$M(q)$, bias $b(q,v)$, Jacobians", K)
    # Row 3: free motion and impulse columns.
    box(30, 41, 30, 13, "free motion\n$v_{\\mathrm{free}}(q,v,a)$", K)
    box(66, 41, 32, 13, "impulse columns $RE$\ncone edges, limits", K)
    # Row 4: the projection.
    box(2, 16, 96, 15, "least-constraint projection\n"
                       "$\\min_{\\beta\\geq 0}\\ \\|v_{\\mathrm{free}} + RE\\beta - \\hat{v}'\\|_{M(q)}$  "
                       "(unrolled FISTA, one CUDA graph)", K, lw=1.6, alpha=0.22)
    # Row 5: output.
    box(26, 1.5, 48, 8, "$v' = v_{\\mathrm{free}} + RE\\beta^*$, positions from $f_\\theta$", D)
    # Arrows.
    arr((22, 87), (22, 77.6))
    arr((42, 92), (54, 74), color=MUTED, lw=0.6)
    arr((76, 87), (76, 77.6))
    arr((66, 64), (50, 54.6)), arr((84, 64), (84, 54.6))
    arr((14, 64), (14, 31.6), txt="target $\\hat{v}'$")
    arr((45, 41), (45, 31.6)), arr((82, 41), (82, 31.6))
    arr((50, 16), (50, 10.1))
    # Legend.
    for i, (c, t) in enumerate([(K, "known"), (L, "learned"), (D, "data")]):
        y = 8.2 - i * 3.3
        ax.add_patch(FancyBboxPatch((79, y - 1), 3, 2, boxstyle="round,pad=0.25", facecolor=c, edgecolor="none",
                                    alpha=0.5))
        ax.text(84, y, t, fontsize=6, color=INK, va="center")
    save(fig, "fig_architecture")


def fig_ant3d():
    """One column. The 3D robot as the layer sees it: 25 candidate contact points, the active ones with
    their friction pyramids, the one-sided joint limits, and the impulse-slot timeline (L3-end)."""
    shot = Shot("Ant-v5", settle=60, azimuth=135, elevation=-30, distance=3.0, width=1500, height=950,
                lookat_dz=-0.12)
    m, d = shot.m, shot.d
    pts, rad = shot.geom_points()
    px = shot.project(pts)
    mu = float(m.geom_friction[1, 0])
    crop = (180, 1320, 120, 900)
    aspect = (crop[1] - crop[0]) / (crop[3] - crop[2])
    img_h = COL / aspect
    tl_h = 0.62
    H = img_h + tl_h
    fig = plt.figure(figsize=(COL, H))
    ax = image_axes(fig, shot, (0, tl_h / H, 1, img_h / H), crop)
    low = pts[:, 2] < 0.03
    ax.scatter(px[~low, 0], px[~low, 1], s=7, c="white", edgecolor=COLOR["L3"], lw=0.7, zorder=4)
    for p in pts[low]:
        pyramid(ax, shot, p, mu, 0.16, COLOR["L3"], alpha=0.32, lw=0.6)
    ax.scatter(px[low, 0], px[low, 1], s=11, c=COLOR["L3"], edgecolor="white", lw=0.5, zorder=5)
    lim = []
    for j in range(1, m.njnt):
        lo, hi = m.jnt_range[j]
        q = d.qpos[m.jnt_qposadr[j]]
        if min(q - lo, hi - q) < 0.05:
            lim.append(d.xanchor[j])
    if lim:
        lp = shot.project(np.array(lim))
        ax.scatter(lp[:, 0], lp[:, 1], s=34, marker=(3, 0, 0), facecolor="none", edgecolor=COLOR["L1"], lw=0.9,
                   zorder=5)
    # Legend card in the frame's top-left corner.
    x0, y0, dy = crop[0] + 34, crop[2] + 36, 46
    rows = 3 if lim else 2
    ax.add_patch(FancyBboxPatch((x0 - 22, y0 - 26), 560, dy * rows + 6, boxstyle="round,pad=6", facecolor=BG,
                                edgecolor="none", alpha=0.92, zorder=5))
    ax.scatter([x0], [y0], s=7, c="white", edgecolor=COLOR["L3"], lw=0.7, zorder=6)
    label(ax, (x0 + 18, y0), f"{len(pts)} contact candidates", size=6, box=False)
    ax.scatter([x0], [y0 + dy], s=11, c=COLOR["L3"], edgecolor="white", lw=0.5, zorder=6)
    label(ax, (x0 + 18, y0 + dy), f"{int(low.sum())} active, friction pyramid ($\\mu$ = {mu:.0f})", size=6,
          box=False)
    if lim:
        ax.scatter([x0], [y0 + 2 * dy], s=26, marker=(3, 0, 0), facecolor="none", edgecolor=COLOR["L1"], lw=0.9,
                   zorder=6)
        label(ax, (x0 + 18, y0 + 2 * dy), f"{len(lim)} joints at a limit (one-sided)", size=6, box=False)
    # Impulse-slot timeline under the frame.
    sub_ms = 1000 * m.opt.timestep  # one physics substep (Ant: 10 ms, 5 per 50 ms control step)
    tl = fig.add_axes((0.06, 0.0, 0.88, tl_h / H * 0.98))
    tl.set_xlim(-0.35, 5.35), tl.set_ylim(-1.35, 1.25), tl.axis("off")
    tl.plot([0, 5], [0, 0], color=MUTED, lw=0.8)
    for s in range(6):
        tl.plot([s, s], [-0.15, 0.15], color=MUTED, lw=0.6)
        tl.text(s, -0.5, f"{s * sub_ms:.0f} ms", ha="center", fontsize=5.5, color=MUTED)
    tl.text(2.5, 0.85, f"one control step ({5 * sub_ms:.0f} ms): 5 substeps of free motion", fontsize=6,
            color=INK, ha="center")
    for s, txt, ha in [(0, "slot 0: columns at $q$", "left"), (4, "slot 4: columns at $\\hat{q}'$", "right")]:
        tl.scatter([s], [0], s=24, c=COLOR["L3"], edgecolor="white", lw=0.5, zorder=4)
        tl.text(s + (0.1 if ha == "left" else 0.1), 0.38, txt, fontsize=6, color=TEXT["L3"], ha=ha)
    tl.text(2.5, -1.2, "$v' = v_{\\mathrm{free}} + \\sum_s R_s E_s \\beta_s,\\ \\beta_s \\geq 0$", ha="center",
            fontsize=6.5, color=INK)
    save(fig, "fig_ant3d")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig_teaser", "fig_reachable", "fig_architecture", "fig_ant3d"]:
        globals()[name]()
