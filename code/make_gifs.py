"""Comparison GIFs for the research demonstration, rendered from real recordings (results/demo, made by
demo_record.py on the queue). CPU only: mujoco, numpy, Pillow; never torch, so it can run beside training.

  imagination_<robot>_<case>.gif  One planning step of the stage 5a-D protocol. The solid robot is what
      really happens when the plan is executed; the ghost is what the planner imagines, with the world
      model alone (left, blue) and through the deployed layer (right, green). The ghost's forward
      position is integrated from its imagined forward velocity, which is what the reward pays for;
      its other coordinates are the model's predicted positions (the layer leaves positions to the
      model). case: "largest" is the probe of seed 20 with the largest raw overestimation, "median" the
      probe with the median raw overestimation (selection rules declared before rendering).
  closedloop_hopper.gif  The final iteration of stage 5b MPC on Hopper, seed 13 (the seed with the median
      reward gain), for the single model, the single model with the layer, and five-model PETS.

Usage: python make_gifs.py [imagination|closedloop|check]
"""
import json
import pathlib
import sys

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAME = "Heliostat"  # the layer's name in the GIFs; change here if the paper uses another one
DEMO = pathlib.Path("results/demo")
OUT = pathlib.Path("figures/gifs")
RGB = {"raw": (42, 120, 214), "L3": (27, 175, 122), "pets": (237, 161, 0)}  # palette of make_figures.py
TXT = {"raw": (29, 91, 176), "L3": (15, 125, 87), "pets": (150, 100, 0)}
INK, MUTED, BG, RULE = (11, 11, 11), (82, 81, 78), (252, 252, 251), (228, 227, 223)
FONT, BOLD = "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"
VIEW = {"Hopper-v5": dict(distance=2.6, elevation=-8, z=0.95),
        "HalfCheetah-v5": dict(distance=3.6, elevation=-10, z=0.45)}
ROBOT = {"Hopper-v5": "Hopper", "HalfCheetah-v5": "HalfCheetah"}


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


class Scene:
    """One offscreen renderer for one robot (a second live renderer in a process renders black)."""

    def __init__(self, env_name, W, H):
        env = gym.make(env_name)
        self.m = env.unwrapped.model
        self.m.mat_reflectance[:] = 0  # no mirror image of the robot in the floor
        self.d = mujoco.MjData(self.m)
        self.m.vis.global_.offwidth, self.m.vis.global_.offheight = max(W, 1600), max(H, 1200)
        self.r = mujoco.Renderer(self.m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        v = VIEW[env_name]
        self.cam.azimuth, self.cam.elevation, self.cam.distance, self.z = 90, v["elevation"], v["distance"], v["z"]
        self.robot = self.m.geom_bodyid > 0

    def frame(self, qpos, x_cam, mask=False):
        self.d.qpos[:] = qpos
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)
        self.cam.lookat[:] = [x_cam, 0.0, self.z]
        self.r.update_scene(self.d, self.cam)
        img = self.r.render().copy()
        if not mask:
            return img
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, self.cam)
        seg = self.r.render().copy()
        self.r.disable_segmentation_rendering()
        ids, kinds = seg[..., 0], seg[..., 1]
        m = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        m[m] = self.robot[ids[m]]
        return img, m

    def close(self):
        self.r.close()


def ghost(base, img, mask, color, alpha=0.62):
    out = base.astype(np.float64)
    tint = 0.35 * img[mask] + 0.65 * np.array(color, dtype=np.float64)
    out[mask] = (1 - alpha) * out[mask] + alpha * tint
    return out.astype(np.uint8)


def reward(env_name, obs_next, act, nq_obs):
    vx = obs_next[..., nq_obs]
    if env_name.startswith("Hopper"):
        return vx + 1.0 - 1e-3 * (act ** 2).sum(-1)
    return vx - 0.1 * (act ** 2).sum(-1)


def healthy(env_name, o):
    if not env_name.startswith("Hopper"):
        return np.ones(o.shape[:-1], dtype=bool)
    return (o[..., 0] > 0.7) & (np.abs(o[..., 1]) < 0.2) & (np.abs(o[..., 1:]) < 100).all(-1)


def save_gif(frames, path, ms):
    """One shared palette for all frames (no flicker, small file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    picks = frames[:: max(1, len(frames) // 12)]
    w, h = frames[0].size
    sheet = Image.new("RGB", (w, h * len(picks) + 40), BG)
    for i, f in enumerate(picks):
        sheet.paste(f, (0, h * i))
    # Reserve the label colours and their anti-aliasing blends with the background in the palette.
    keys = [INK, MUTED, RULE, (192, 57, 43)] + list(RGB.values()) + list(TXT.values())
    dr = ImageDraw.Draw(sheet)
    for j, c in enumerate(keys):
        for k, a in enumerate((1.0, 0.75, 0.5, 0.25)):
            mix = tuple(int(a * c[n] + (1 - a) * BG[n]) for n in range(3))
            dr.rectangle([j * 40 + k * 10, h * len(picks), j * 40 + k * 10 + 9, h * len(picks) + 39], fill=mix)
    pal = sheet.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=ms, loop=0, optimize=True, disposal=1)
    print(f"wrote {path} ({len(frames)} frames, {path.stat().st_size / 1e6:.1f} MB)")


# ----------------------------------------------------------------------------- imagination GIFs
def imagined_qpos(x0, states, nq_obs, dt):
    """Imagined states (H, obs) -> qpos (H, nq): x integrated from the imagined forward velocity."""
    x = x0 + dt * np.cumsum(states[:, nq_obs])
    return np.concatenate([x[:, None], states[:, :nq_obs]], 1)


def running_return(env_name, states, plan, nq_obs):
    r = reward(env_name, states, plan, nq_obs)
    alive = np.concatenate([[True], np.cumprod(healthy(env_name, states))[:-1].astype(bool)])
    return np.cumsum(r * alive)


def imagination(env_name, case, sub=5, hold=14, W=460, H=300):
    z = np.load(DEMO / f"{env_name}_seed20_imagine.npz")
    meta = json.loads(str(z["meta"]))
    nq_obs, dt = meta["nq_obs"], meta["dt"]
    over = z["R_raw"] - z["R_real"]
    i = int(np.argmax(over)) if case == "largest" else int(np.argsort(over)[len(over) // 2])
    plan, n_real = z["plan"][i], int(z["real_len"][i])
    q0 = z["q0"][i]
    real_q = np.concatenate([q0[None], z["real_q"][i][:n_real]])
    real_q = np.concatenate([real_q, np.repeat(real_q[-1:], len(plan) + 1 - len(real_q), 0)])  # hold after a fall
    raw_q = np.concatenate([q0[None], imagined_qpos(q0[0], z["raw"][i], nq_obs, dt)])
    dep_q = np.concatenate([q0[None], imagined_qpos(q0[0], z["dep"][i], nq_obs, dt)])
    ret_raw = np.concatenate([[0], running_return(env_name, z["raw"][i], plan, nq_obs)])
    ret_dep = np.concatenate([[0], running_return(env_name, z["dep"][i], plan, nq_obs)])
    real_obs = np.concatenate([z["real_q"][i][:n_real, 1:], z["real_v"][i][:n_real]], 1)
    ret_real = np.concatenate([[0], np.cumsum(reward(env_name, real_obs, plan[:n_real], nq_obs))])
    ret_real = np.concatenate([ret_real, np.repeat(ret_real[-1:], len(plan) + 1 - len(ret_real))])
    for name, a, b in [("raw", ret_raw[-1], z["R_raw"][i]), ("deployed", ret_dep[-1], z["R_dep"][i]),
                       ("real", ret_real[-1], z["R_real"][i])]:
        assert abs(a - b) < 1e-3 * max(1, abs(b)), (name, a, b)  # recomputed returns match the recording
    # Context for the caption: the median share removed over all probes of Table 2, run 2 (seeds 20-24),
    # which this recording reproduces exactly for seed 20.
    ref = [p for f in sorted(pathlib.Path("results/stage5a_deployed").glob(f"{env_name}_seed*.json"))
           for p in json.loads(f.read_text())["probes"]]
    ov_all = np.array([p["R_raw"] - p["R_real"] for p in ref])
    dep_all = np.array([p["R_raw"] - p["R_L3_deployed"] for p in ref])
    removed = dep_all[ov_all > 1] / ov_all[ov_all > 1]

    sc = Scene(env_name, W, H)
    head, foot, gap = 58, 74, 10
    fw, fh = 2 * W + 3 * gap, head + H + foot
    f_title, f_lab, f_num, f_small = font(17, True), font(14, True), font(14), font(12)
    T = len(plan)
    frames = []
    slow = 0.060 * sub / dt  # each 60 ms frame shows dt / sub seconds
    for k in range(T * sub + 1):
        t = k / sub
        j, w = min(int(t), T - 1), t - min(int(t), T - 1)
        lerp = lambda q: (1 - w) * q[j] + w * q[j + 1]
        qr = lerp(real_q)
        img_real = sc.frame(qr, x_cam=qr[0] + 0.25)
        panels = []
        for q in (raw_q, dep_q):
            img_g, msk = sc.frame(lerp(q), x_cam=qr[0] + 0.25, mask=True)
            panels.append(ghost(img_real, img_g, msk, RGB["raw" if q is raw_q else "L3"]))
        canvas = Image.new("RGB", (fw, fh), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((gap, 10), f"{ROBOT[env_name]}: what the planner imagines (ghost) vs what really happens (solid)",
                font=f_title, fill=INK)
        dr.text((gap, 34), f"one 15-step plan, t = {t * dt:.3f} s of {T * dt:.2f} s, slowed down {slow:.0f}x",
                font=f_small, fill=MUTED)
        r_now = np.interp(t, np.arange(T + 1), ret_real)
        for p, (img, key, title, ret) in enumerate([(panels[0], "raw", "World model alone", ret_raw),
                                                     (panels[1], "L3", f"World model + {NAME}", ret_dep)]):
            x0 = gap + p * (W + gap)
            canvas.paste(Image.fromarray(img), (x0, head))
            dr.rectangle([x0, head, x0 + W - 1, head + H - 1], outline=RULE)
            dr.rectangle([x0 + 8, head + 8, x0 + 22, head + 22], fill=RGB[key])
            dr.text((x0 + 28, head + 6), title, font=f_lab, fill=INK)
            im_now = np.interp(t, np.arange(T + 1), ret)
            dr.text((x0, head + H + 8), f"imagined return  {im_now:6.2f}", font=f_num, fill=TXT[key])
            dr.text((x0, head + H + 26), f"real return         {r_now:6.2f}", font=f_num, fill=INK)
            dr.text((x0 + W // 2 + 20, head + H + 8), "gap (exploit)", font=f_small, fill=MUTED)
            dr.text((x0 + W // 2 + 20, head + H + 24), f"{im_now - r_now:+.2f}", font=font(18, True), fill=TXT[key])
        what = "the largest exploit" if case == "largest" else "the median exploit"
        dr.text((gap, fh - 20), f"Seed 20, the probe with {what} of {len(over)}. Across all {len(ref)} probes "
                f"(5 seeds), {NAME} removes a median {np.median(removed):.0%} of the exploit.", font=f_small, fill=MUTED)
        frames.append(canvas)
    frames += [frames[-1]] * hold
    sc.close()
    save_gif(frames, OUT / f"imagination_{ROBOT[env_name].lower()}_{case}.gif", ms=60)
    return {"probe": i, "step": int(z["step"][i]), "R_raw": float(z["R_raw"][i]), "R_dep": float(z["R_dep"][i]),
            "R_real": float(z["R_real"][i]), "median_removed": float(np.median(removed)), "meta": meta}


# ----------------------------------------------------------------------------- closed-loop GIF
def real_steps(z, it):
    """Real control steps of one iteration: drop the open-loop checks between pairs of set_state calls."""
    rows, probe = [], False
    for e in np.where(z["it"] == it)[0]:
        k = z["kind"][e]
        if k == 1:
            probe = not probe
        elif k == 2:
            if rows:
                rows[-1]["reset_after"] = True
        elif not probe:
            rows.append({"q": z["qpos"][e], "r": float(z["rew"][e]), "done": bool(z["done"][e]), "reset_after": False})
    return rows


def closedloop(env_name="Hopper-v5", seed=13, every=2, W=330, H=250):
    methods = [("single", "raw", "World model alone"), ("l3", "L3", f"World model + {NAME}"),
               ("pets", "pets", "PETS (5 models)")]
    runs = {}
    for m, _, _ in methods:
        z = np.load(DEMO / f"{env_name}_{m}_seed{seed}_closed.npz")
        meta = json.loads(str(z["meta"]))
        runs[m] = {"rows": real_steps(z, it=5), "meta": meta}
    n = min(len(r["rows"]) for r in runs.values())
    sc = Scene(env_name, W, H)
    head, foot, gap = 58, 64, 10
    fw, fh = 3 * W + 4 * gap, head + H + foot
    f_title, f_lab, f_num, f_small = font(17, True), font(14, True), font(14), font(12)
    dt = 0.008
    state = {m: {"cum": 0.0, "falls": 0, "flash": 0, "xcam": runs[m]["rows"][0]["q"][0]} for m, _, _ in methods}
    frames = []
    for s in range(n):
        for m, _, _ in methods:
            row = runs[m]["rows"][s]
            st = state[m]
            st["cum"] += row["r"]
            if row["done"]:
                st["falls"] += 1
                st["flash"] = 12
        if s % every:
            continue
        canvas = Image.new("RGB", (fw, fh), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((gap, 10), f"{ROBOT[env_name]}: closed-loop planning with a learned world model (real simulator)",
                font=f_title, fill=INK)
        dr.text((gap, 34), f"final training iteration, seed {seed}, t = {(s + 1) * dt:.2f} s of {n * dt:.1f} s, "
                f"slowed down {0.040 / (dt * every):.1f}x", font=f_small, fill=MUTED)
        for p, (m, key, title) in enumerate(methods):
            row, st = runs[m]["rows"][s], state[m]
            st["xcam"] += 0.15 * (row["q"][0] - st["xcam"])
            img = sc.frame(row["q"], x_cam=st["xcam"])
            x0 = gap + p * (W + gap)
            canvas.paste(Image.fromarray(img), (x0, head))
            dr.rectangle([x0, head, x0 + W - 1, head + H - 1], outline=RULE)
            dr.rectangle([x0 + 8, head + 8, x0 + 22, head + 22], fill=RGB[key])
            dr.text((x0 + 28, head + 6), title, font=f_lab, fill=INK)
            if st["flash"] > 0:
                dr.text((x0 + 10, head + H - 26), "fell: episode reset", font=f_lab, fill=(192, 57, 43))
                st["flash"] -= every
            dr.text((x0, head + H + 8), f"reward so far  {st['cum']:7.1f}", font=f_num, fill=TXT[key])
            dr.text((x0, head + H + 27), f"falls  {st['falls']}", font=f_num, fill=INK)
            final = runs[m]["meta"]["log"][-1]["reward_per_step"]
            dr.text((x0 + W // 2 + 10, head + H + 8), "iteration mean", font=f_small, fill=MUTED)
            dr.text((x0 + W // 2 + 10, head + H + 24), f"{final:.2f} / step", font=font(16, True), fill=TXT[key])
        frames.append(canvas)
    frames += [frames[-1]] * 20
    sc.close()
    save_gif(frames, OUT / "closedloop_hopper.gif", ms=40)
    return {m: {"matches_published": runs[m]["meta"]["matches_published"], "falls": state[m]["falls"],
                "cum_reward": state[m]["cum"]} for m, _, _ in methods}


if __name__ == "__main__":
    what = sys.argv[1:] or ["imagination", "closedloop"]
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    if "check" in what:  # renders one frame per robot, no recordings needed
        for env_name in VIEW:
            sc = Scene(env_name, 460, 300)
            q = gym.make(env_name).unwrapped.init_qpos.copy()
            base = sc.frame(q, x_cam=0.25)
            q2 = q.copy()
            q2[0] += 0.6
            img, msk = sc.frame(q2, x_cam=0.25, mask=True)
            sc.close()
            Image.fromarray(ghost(base, img, msk, RGB["raw"])).save(OUT / f"check_{ROBOT[env_name].lower()}.png")
            print(env_name, img.shape, "robot pixels", int(msk.sum()))
    if "imagination" in what:
        for env_name in VIEW:
            if (DEMO / f"{env_name}_seed20_imagine.npz").exists():
                for case in ("largest", "median"):
                    report[f"{env_name}|{case}"] = imagination(env_name, case)
    if "closedloop" in what and all((DEMO / f"Hopper-v5_{m}_seed13_closed.npz").exists() for m in ("single", "l3", "pets")):
        report["closedloop"] = closedloop()
    if report:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "gifs_report.json").write_text(json.dumps(report, indent=1, default=str))
        print(json.dumps(report, indent=1, default=str)[:3000])
