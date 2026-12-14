"""Presentation-quality versions of the demonstration GIFs: 1920-px MP4 (H.264) for talks and project pages,
plus a 960-px GIF made from the same frames. Same recordings, same selection rules and same numbers as
make_gifs.py (whose data functions are reused); only the look changes:

  * light floor and sky, one slate colour for the robot, no floor reflection (model visuals only; the
    physics and the recorded states are untouched),
  * 8x multisample anti-aliasing and 4096-px shadows,
  * fewer, larger labels.

CPU only (mujoco, numpy, Pillow, the ffmpeg binary); never torch, so it can run beside training.
Writes figures/videos/{closedloop_hopper,imagination_<robot>_<case>}.{mp4,gif}.
Usage: python make_videos.py [closedloop] [imagination] [still]
"""
import json
import pathlib
import shutil
import subprocess
import sys

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from make_gifs import (BG, DEMO, INK, MUTED, NAME, RGB, ROBOT, RULE, TXT, VIEW, font, ghost, healthy,
                       imagined_qpos, real_steps, reward, running_return, save_gif)

OUT = pathlib.Path("figures/videos")
SLATE = (0.37, 0.41, 0.47, 1.0)
SKY_TOP, SKY_BOTTOM = np.array([250, 250, 248]), np.array([214, 220, 228])
FLOOR_DARK, FLOOR_LIGHT = np.array([204, 206, 203]), np.array([228, 229, 225])


class StyledScene:
    """Offscreen renderer with restyled visuals. Textures are recoloured before the renderer is created,
    because the renderer uploads them once."""

    def __init__(self, env_name, W, H):
        m = gym.make(env_name).unwrapped.model
        m.mat_reflectance[:] = 0
        for t in range(m.ntex):
            adr, n = m.tex_adr[t], m.tex_width[t] * m.tex_height[t] * m.tex_nchannel[t]
            px = m.tex_data[adr:adr + n].reshape(-1, m.tex_nchannel[t]).astype(np.float64)
            lum = px[:, :3].mean(1) / max(1.0, px[:, :3].mean(1).max())
            if m.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                px[:, :3] = lum[:, None] * SKY_TOP + (1 - lum[:, None]) * SKY_BOTTOM
            elif m.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_2D:
                px[:, :3] = np.where(lum[:, None] > 0.5, FLOOR_LIGHT, FLOOR_DARK)
            else:  # the robot's cube texture: white, so the geom colour shows unchanged
                px[:, :3] = 255
            m.tex_data[adr:adr + n] = px.astype(np.uint8).ravel()
        robot = m.geom_bodyid > 0
        m.geom_rgba[robot] = SLATE
        m.geom_rgba[~robot] = (1, 1, 1, 1)
        floor_mats = {int(i) for i in m.geom_matid[~robot] if i >= 0}
        for i in floor_mats:  # matte floor: the original specular 1 washes the checker out to white
            m.mat_specular[i], m.mat_shininess[i] = 0.03, 0.05
        m.vis.quality.offsamples, m.vis.quality.shadowsize = 8, 4096
        # The model's directional light (diffuse 1) plus a brighter headlight clips the floor to white.
        m.light_diffuse[:] = 0.55
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.32, 0.22, 0.05
        m.vis.global_.offwidth, m.vis.global_.offheight = max(W, 2048), max(H, 1536)
        self.m, self.d, self.robot = m, mujoco.MjData(m), robot
        self.r = mujoco.Renderer(m, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        v = VIEW[env_name]
        self.cam.azimuth, self.cam.elevation, self.cam.distance, self.z = 90, v["elevation"], v["distance"], v["z"]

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
        msk = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        msk[msk] = self.robot[ids[msk]]
        return img, msk

    def close(self):
        self.r.close()


class Writer:
    """Streams full-size frames to ffmpeg (H.264) and keeps half-size copies for the GIF."""

    def __init__(self, path, size, fps, gif_every):
        self.path, self.fps, self.gif_every, self.n, self.small = path, fps, gif_every, 0, []
        path.parent.mkdir(parents=True, exist_ok=True)
        exe = shutil.which("ffmpeg")
        assert exe, "ffmpeg not found on PATH"
        self.proc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                      "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                                      "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags",
                                      "+faststart", str(path.with_suffix(".mp4"))], stdin=subprocess.PIPE)

    def add(self, img, repeat=1):
        for _ in range(repeat):
            self.proc.stdin.write(np.asarray(img, dtype=np.uint8).tobytes())
            if self.n % self.gif_every == 0:
                self.small.append(img.resize((img.width // 2, img.height // 2), Image.LANCZOS))
            self.n += 1

    def close(self):
        self.proc.stdin.close()
        assert self.proc.wait() == 0, "ffmpeg failed"
        mp4 = self.path.with_suffix(".mp4")
        print(f"wrote {mp4} ({self.n} frames at {self.fps} fps, {mp4.stat().st_size / 1e6:.1f} MB)")
        save_gif(self.small, self.path.with_suffix(".gif"), ms=round(1000 * self.gif_every / self.fps))


def label(dr, x, y, key, text, size):
    r = size // 2
    dr.ellipse([x, y + size // 2 - r // 2 - 2, x + r + 4, y + size // 2 + r // 2 + 2], fill=RGB[key])
    dr.text((x + r + 14, y), text, font=font(size, True), fill=INK)


def number(dr, x, y, caption, value, color, big=42, small=19):
    dr.text((x, y), caption, font=font(small), fill=MUTED)
    dr.text((x, y + small + 6), value, font=font(big, True), fill=color)


# ----------------------------------------------------------------------------- closed loop
def closedloop(env_name="Hopper-v5", seed=13, fps=50):
    methods = [("single", "raw", "World model alone"), ("l3", "L3", f"World model + {NAME}"),
               ("pets", "pets", "PETS, 5 models")]
    runs = {}
    for m, _, _ in methods:
        z = np.load(DEMO / f"{env_name}_{m}_seed{seed}_closed.npz")
        meta = json.loads(str(z["meta"]))
        assert meta["matches_published"], m
        runs[m] = {"rows": real_steps(z, it=5), "meta": meta}
    n = min(len(r["rows"]) for r in runs.values())
    gap, W, H, head, foot = 24, 608, 456, 118, 150
    FW, FH = 3 * W + 4 * gap, head + H + foot
    sc = StyledScene(env_name, W, H)
    dt = 0.008
    wr = Writer(OUT / "closedloop_hopper", (FW, FH), fps, gif_every=4)
    st = {m: {"cum": 0.0, "falls": 0, "flash": 0, "xcam": runs[m]["rows"][0]["q"][0]} for m, _, _ in methods}
    for s in range(n):
        canvas = Image.new("RGB", (FW, FH), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((gap, 22), "Planning with a learned world model, on the real simulator", font=font(34, True), fill=INK)
        dr.text((gap, 70), f"Hopper, seed {seed}, final training iteration  ·  t = {(s + 1) * dt:.2f} s  ·  "
                f"slowed down {1 / (dt * fps):.1f}x", font=font(21), fill=MUTED)
        for p, (m, key, title) in enumerate(methods):
            row, sm = runs[m]["rows"][s], st[m]
            sm["cum"] += row["r"]
            if row["done"]:
                sm["falls"] += 1
                sm["flash"] = 25
            sm["xcam"] += 0.08 * (row["q"][0] - sm["xcam"])
            x0 = gap + p * (W + gap)
            canvas.paste(Image.fromarray(sc.frame(row["q"], x_cam=sm["xcam"])), (x0, head))
            dr.rectangle([x0, head, x0 + W - 1, head + H - 1], outline=RULE, width=2)
            label(dr, x0 + 14, head + 12, key, title, 24)
            if sm["flash"] > 0:
                dr.text((x0 + 16, head + H - 44), "fell, episode restarts", font=font(24, True), fill=(192, 57, 43))
                sm["flash"] -= 1
            number(dr, x0, head + H + 18, "reward collected", f"{sm['cum']:.0f}", TXT[key])
            number(dr, x0 + 250, head + H + 18, "falls", f"{sm['falls']}", INK)
            per = runs[m]["meta"]["log"][-1]["reward_per_step"]
            number(dr, x0 + 400, head + H + 18, "per step", f"{per:.2f}", TXT[key])
        wr.add(canvas)
    note = ("Seed chosen before rendering: median gain of the pre-registered seeds 10-14. Over ten seeds the layer "
            "adds +0.41 reward per step to the model alone (10 of 10 seeds, exact p = 0.002).")
    dr.rectangle([0, FH - 34, FW, FH], fill=BG)
    dr.text((gap, FH - 30), note, font=font(18), fill=MUTED)
    wr.add(canvas, repeat=fps * 3)
    sc.close()
    wr.close()


# ----------------------------------------------------------------------------- imagination
def prep(env_name, case):
    """Identical selection and checks to make_gifs.imagination."""
    z = np.load(DEMO / f"{env_name}_seed20_imagine.npz")
    meta = json.loads(str(z["meta"]))
    assert meta["max_abs_diff_vs_table2_run2"] == 0.0
    nq_obs, dt = meta["nq_obs"], meta["dt"]
    over = z["R_raw"] - z["R_real"]
    i = int(np.argmax(over)) if case == "largest" else int(np.argsort(over)[len(over) // 2])
    plan, n_real, q0 = z["plan"][i], int(z["real_len"][i]), z["q0"][i]
    T = len(plan)
    real_q = np.concatenate([q0[None], z["real_q"][i][:n_real]])
    real_q = np.concatenate([real_q, np.repeat(real_q[-1:], T + 1 - len(real_q), 0)])
    raw_q = np.concatenate([q0[None], imagined_qpos(q0[0], z["raw"][i], nq_obs, dt)])
    dep_q = np.concatenate([q0[None], imagined_qpos(q0[0], z["dep"][i], nq_obs, dt)])
    ret_raw = np.concatenate([[0], running_return(env_name, z["raw"][i], plan, nq_obs)])
    ret_dep = np.concatenate([[0], running_return(env_name, z["dep"][i], plan, nq_obs)])
    real_obs = np.concatenate([z["real_q"][i][:n_real, 1:], z["real_v"][i][:n_real]], 1)
    ret_real = np.concatenate([[0], np.cumsum(reward(env_name, real_obs, plan[:n_real], nq_obs))])
    ret_real = np.concatenate([ret_real, np.repeat(ret_real[-1:], T + 1 - len(ret_real))])
    for a, b in [(ret_raw[-1], z["R_raw"][i]), (ret_dep[-1], z["R_dep"][i]), (ret_real[-1], z["R_real"][i])]:
        assert abs(a - b) < 1e-3 * max(1, abs(b)), (a, b)
    ref = [p for f in sorted(pathlib.Path("results/stage5a_deployed").glob(f"{env_name}_seed*.json"))
           for p in json.loads(f.read_text())["probes"]]
    ov = np.array([p["R_raw"] - p["R_real"] for p in ref])
    rm = np.array([p["R_raw"] - p["R_L3_deployed"] for p in ref])
    return dict(T=T, dt=dt, real_q=real_q, raw_q=raw_q, dep_q=dep_q, ret_raw=ret_raw, ret_dep=ret_dep,
                ret_real=ret_real, n_probes=len(over), n_ref=len(ref), median=float(np.median(rm[ov > 1] / ov[ov > 1])))


def imagination(env_name, case, fps=30, sub=12):
    d = prep(env_name, case)
    gap, W, H, head, foot = 16, 936, 560, 118, 168
    FW, FH = 2 * W + 3 * gap, head + H + foot
    sc = StyledScene(env_name, W, H)
    T, dt = d["T"], d["dt"]
    wr = Writer(OUT / f"imagination_{ROBOT[env_name].lower()}_{case}", (FW, FH), fps, gif_every=2)
    for k in range(T * sub + 1):
        t = k / sub
        j = min(int(t), T - 1)
        w = t - j
        lerp = lambda q: (1 - w) * q[j] + w * q[j + 1]
        qr = lerp(d["real_q"])
        base = sc.frame(qr, x_cam=qr[0] + 0.3)
        canvas = Image.new("RGB", (FW, FH), BG)
        dr = ImageDraw.Draw(canvas)
        dr.text((gap + 8, 22), "What the planner imagines (ghost) vs what really happens (solid)",
                font=font(34, True), fill=INK)
        dr.text((gap + 8, 70), f"{ROBOT[env_name]}, one 15-step plan  ·  t = {t * dt:.3f} s of {T * dt:.2f} s  ·  "
                f"slowed down {1 / (dt / sub * fps):.0f}x", font=font(21), fill=MUTED)
        r_now = np.interp(t, np.arange(T + 1), d["ret_real"])
        for p, (q, key, title, ret) in enumerate([(d["raw_q"], "raw", "World model alone", d["ret_raw"]),
                                                   (d["dep_q"], "L3", f"World model + {NAME}", d["ret_dep"])]):
            img, msk = sc.frame(lerp(q), x_cam=qr[0] + 0.3, mask=True)
            x0 = gap + p * (W + gap)
            canvas.paste(Image.fromarray(ghost(base, img, msk, RGB[key], alpha=0.58)), (x0, head))
            dr.rectangle([x0, head, x0 + W - 1, head + H - 1], outline=RULE, width=2)
            label(dr, x0 + 16, head + 14, key, title, 26)
            im_now = np.interp(t, np.arange(T + 1), ret)
            number(dr, x0 + 4, head + H + 18, "imagined return", f"{im_now:.1f}", TXT[key])
            number(dr, x0 + 270, head + H + 18, "real return", f"{r_now:.1f}", INK)
            number(dr, x0 + 520, head + H + 18, "gap the planner exploits", f"{im_now - r_now:+.1f}", TXT[key])
        what = "largest" if case == "largest" else "median"
        dr.text((gap + 8, FH - 32), f"Seed 20, the probe with the {what} exploit of {d['n_probes']} (rule fixed before "
                f"rendering). Across all {d['n_ref']} probes, {NAME} removes a median {d['median']:.0%} of the "
                f"exploit.", font=font(18), fill=MUTED)
        wr.add(canvas, repeat=fps * 3 if k == T * sub else 1)
    sc.close()
    wr.close()


if __name__ == "__main__":
    what = sys.argv[1:] or ["closedloop", "imagination"]
    OUT.mkdir(parents=True, exist_ok=True)
    if "still" in what:  # one styled frame per robot, to check the look
        for env_name in VIEW:
            sc = StyledScene(env_name, 936, 560)
            q = gym.make(env_name).unwrapped.init_qpos.copy()
            base = sc.frame(q, x_cam=0.3)
            q2 = q.copy()
            q2[0] += 0.6
            img, msk = sc.frame(q2, x_cam=0.3, mask=True)
            sc.close()
            Image.fromarray(ghost(base, img, msk, RGB["L3"], alpha=0.58)).save(OUT / f"still_{ROBOT[env_name].lower()}.png")
            print("still", env_name)
    if "imagination" in what:
        for env_name in VIEW:
            for case in ("largest", "median"):
                imagination(env_name, case)
    if "closedloop" in what:
        closedloop()
