"""Cinematic concept video for the research demonstration: figures/video/concept.mp4 (1920x1080, 30 fps, ~2 min).

Version 3 (9 Dec): "corrector, critic, or just a second opinion?", with the stage 19 control.
What is recorded and what is concept:
  * Scenes "problem" and "corrector" show real recordings (results/demo, made by demo_record.py): for the
    recorded plan with the largest exploit on Hopper and on HalfCheetah (seed 20, the selection rule of
    make_gifs.py), what the planner imagines with the world model alone (cyan), the same plan through the layer
    (green), and what really happens (solid robot). The opening shots and the backdrops are the recorded
    closed-loop Hopper run (stage 5b, seed 13, final iteration).
  * "Corrector or critic?" plots one dot per seed from results/stage4: the change in the planner's
    over-optimism (imagined minus real return) against the same planner on the plain learned model.
  * "The result" shows the reward gains of agreement scoring on all three robots; "the stress test" shows
    stage 16 (a layer built from a robot model with wrong masses). Its robot colours illustrate the wrong
    models tested (the mass factors of l3m12 and of l3mr, seed 10); the motion is the recorded Hopper run.
  * "The control" (stage 19) shows the reward of the plain model, the physics critic and a second learned model
    used as critic. Stages 17 and 18 are in the fine print only, with every reading.
  * Every number on screen is computed here from the recordings, results/stage4, results/stage5a_deployed and
    results/stats_review.json, and the claims are asserted against the pre-registered test outcomes.
  * The use-case shot (a quadruped walking with a ghost of its own future) is a concept shot: a scripted gait
    in the real simulator, labelled CONCEPT on screen.
Model visuals are restyled (dark sky and floor, fog, glossy floor); physics and recorded states are untouched.
CPU only (mujoco, numpy, scipy, Pillow, the ffmpeg binary); never torch, so it runs beside training.
Usage: python make_video.py preview [stats.json]  # stills of every scene in figures/video/preview
       python make_video.py full                  # the video (and its soundtrack, synthesised here)
The optional stats file replaces results/stats_review.json (used to dry-run the stage 17/18 scene).
"""
import json
import pathlib
import shutil
import subprocess
import sys

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, lfilter
from scipy.spatial import ConvexHull

from make_gifs import DEMO, NAME, imagined_qpos, real_steps, reward, running_return

OUT = pathlib.Path("figures/video")
W, H, BAR, FPS = 1920, 1080, 138, 30
CH = H - 2 * BAR  # 2.39:1 picture
CYAN, GREEN, GOLD, RED = (88, 204, 255), (96, 236, 172), (255, 198, 96), (255, 96, 84)
TEXT, DIM = (238, 236, 230), (150, 150, 146)
HEAVY, LIGHT, NEUTRAL = (255, 128, 84), (88, 204, 255), (214, 210, 202)  # stress test: heavier / lighter link
ENVS3 = ("Hopper-v5", "HalfCheetah-v5", "Ant-v5")
SHORT = {"Hopper-v5": "HOPPER", "HalfCheetah-v5": "HALFCHEETAH", "Ant-v5": "ANT"}
PLAIN = {"Hopper-v5": "Hopper", "HalfCheetah-v5": "HalfCheetah", "Ant-v5": "Ant"}
STATS = "results/stats_review.json"
FD = "C:/Windows/Fonts/"
_fonts = {}


def font(name, size):
    key = (name, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FD + {"light": "segoeuil.ttf", "semi": "segoeuisl.ttf",
                                               "reg": "segoeui.ttf", "bahn": "bahnschrift.ttf"}[name], size)
    return _fonts[key]


def ease(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def window(t, t0, t1, fade=0.6):
    return float(ease((t - t0) / fade) * ease((t1 - t) / fade))


# ----------------------------------------------------------------------------- data (all from recordings)
def probe(env_name):
    z = np.load(DEMO / f"{env_name}_seed20_imagine.npz")
    meta = json.loads(str(z["meta"]))
    nq, dt = meta["nq_obs"], meta["dt"]
    over = z["R_raw"] - z["R_real"]
    i = int(np.argmax(over))  # "largest" rule of make_gifs.py
    plan, n_real, q0 = z["plan"][i], int(z["real_len"][i]), z["q0"][i]
    T = len(plan)
    real_q = np.concatenate([q0[None], z["real_q"][i][:n_real]])
    real_q = np.concatenate([real_q, np.repeat(real_q[-1:], T + 1 - len(real_q), 0)])
    raw_q = np.concatenate([q0[None], imagined_qpos(q0[0], z["raw"][i], nq, dt)])
    dep_q = np.concatenate([q0[None], imagined_qpos(q0[0], z["dep"][i], nq, dt)])
    ret_raw = np.concatenate([[0], running_return(env_name, z["raw"][i], plan, nq)])
    ret_dep = np.concatenate([[0], running_return(env_name, z["dep"][i], plan, nq)])
    real_obs = np.concatenate([z["real_q"][i][:n_real, 1:], z["real_v"][i][:n_real]], 1)
    ret_real = np.concatenate([[0], np.cumsum(reward(env_name, real_obs, plan[:n_real], nq))])
    ret_real = np.concatenate([ret_real, np.repeat(ret_real[-1:], T + 1 - len(ret_real))])
    for a, b in [(ret_raw[-1], z["R_raw"][i]), (ret_dep[-1], z["R_dep"][i]), (ret_real[-1], z["R_real"][i])]:
        assert abs(a - b) < 1e-3 * max(1, abs(b))  # recomputed returns match the recording
    ref = [p for f in sorted(pathlib.Path("results/stage5a_deployed").glob(f"{env_name}_seed*.json"))
           for p in json.loads(f.read_text())["probes"]]
    ov = np.array([p["R_raw"] - p["R_real"] for p in ref])
    rem = np.array([p["R_raw"] - p["R_L3_deployed"] for p in ref])
    # v2: the share of the total exploited return removed, the statistic the abstract quotes (62% and 89%)
    return dict(real=real_q, raw=raw_q, dep=dep_q, ret_raw=ret_raw, ret_dep=ret_dep, ret_real=ret_real, T=T,
                dt=dt, i=i, removed=float(rem.sum() / ov.sum()), n_ref=len(ref),
                real_dx=float(real_q[-1, 0] - real_q[0, 0]))


def lerp(q, t):
    T = len(q) - 1
    t = float(np.clip(t, 0, T))
    j = min(int(t), T - 1)
    w = t - j
    return (1 - w) * q[j] + w * q[j + 1]


def closed_rows(method, a, b):
    z = np.load(DEMO / f"Hopper-v5_{method}_seed13_closed.npz")
    rows = real_steps(z, it=5)[a:b]
    assert not any(r["reset_after"] for r in rows[:-1]), "segment crosses an episode reset"
    return np.array([r["q"] for r in rows])


def four_way(r, need):
    """The stage 17/18 reading of a paired reward comparison, exactly as readout.py applies it."""
    lo, hi = r["ci95"]
    return "BEATS" if lo > 0 and r["n_positive"] >= need else "FAVOURS" if lo > 0 else "LOSES" if hi < 0 else "MATCHES"


def results(stats_path=STATS):
    """Every claim on screen, computed from the result files and asserted against the pre-registered outcomes."""
    from analyze4 import load, over, score
    rl = json.load(open(stats_path))["rl"]
    runs = load()
    g = lambda env, lab, met, a, b: rl.get(f"{env}|{lab}|{met}|{a}-{b}")
    mean_score = lambda env, m, seeds: float(np.mean([score(runs[(env, m)][s]) for s in seeds]))
    out = {"twist": {}, "gain": {}}
    # 04 corrector or critic: per seed, the change in over-optimism against the plain model, in % of the plain
    # model's mean over-optimism on that robot (seeds 10-19; the corrector has five seeds on Ant)
    for env in ENVS3:
        S = runs[(env, "single")]
        base = float(np.mean([over(S[s]) for s in range(10, 20)]))
        out["twist"][env] = {m: [100 * (over(runs[(env, m)][s]) - over(S[s])) / base
                                 for s in range(10, 20) if s in runs[(env, m)]] for m in ("l3", "l3_agree")}
        o = g(env, "seeds10_19", "overestimation", "l3_agree", "single")
        r = g(env, "seeds10_19", "reward", "l3_agree", "single")
        assert len(o["seeds"]) == 10 and o["n_positive"] == 0 and o["ci95"][1] < 0  # G1, and every seed lower
        assert len(r["seeds"]) == 10 and r["ci95"][0] > 0 and r["sign_p"] < 0.05  # G2
        assert all(v < 0 for v in out["twist"][env]["l3_agree"])
        seeds = list(range(10, 20))
        gain = 100 * (mean_score(env, "l3_agree", seeds) - mean_score(env, "single", seeds)) / mean_score(env, "single", seeds)
        out["gain"][env] = (gain, r["n_positive"], len(r["seeds"]))
    up = [env for env in ENVS3 if g(env, "seeds10_19", "overestimation", "l3", "single")["ci95"][0] > 0]
    assert up == ["Hopper-v5", "Ant-v5"], up  # "more over-optimistic on two of three robots"
    assert [round(out["gain"][e][0]) for e in ENVS3] == [4, 118, 67]  # the abstract's numbers
    out["less"] = sum(len(out["twist"][e]["l3_agree"]) for e in ENVS3)  # 30 of 30
    out["more"] = sum(out["gain"][e][1] for e in ENVS3)
    # 06 the stress test (stage 16, seeds 10-14): two wrong robot models on Hopper and HalfCheetah
    less = more = n = 0
    for env in ("Hopper-v5", "HalfCheetah-v5"):
        for v in ("l3m12_agree", "l3mr_agree"):
            o, r = g(env, "seeds10_14", "overestimation", v, "single"), g(env, "seeds10_14", "reward", v, "single")
            assert len(o["seeds"]) == 5 == len(r["seeds"]) and o["ci95"][1] < 0  # R2
            less, more, n = less + 5 - o["n_positive"], more + r["n_positive"], n + 5
    out["stress"] = (less, more, n)
    # the strongest baselines, always named in the fine print
    for env in ("HalfCheetah-v5", "Ant-v5"):
        assert g(env, "seeds10_19", "reward", "l3_agree", "pets_min")["ci95"][1] < 0
    assert g("HalfCheetah-v5", "seeds10_14", "reward", "l3_agree", "tdmpc2")["ci95"][1] < 0
    # 07 beyond ensembles: stage 17 (F1, seeds 10-19) and stage 18 (L1, L2; three times the data, seeds 10-14),
    # read only once every seed of the stage is in
    out["s17"], out["s18"] = {}, {}
    for env in ENVS3:
        r = g(env, "seeds10_19", "reward", "pets_l3_agree", "pets_min")
        if r is not None and len(r["seeds"]) == 10:
            pct = 100 * r["mean_diff"] / mean_score(env, "pets_min", r["seeds"])
            out["s17"][env] = dict(reading=four_way(r, 9), pct=pct, npos=r["n_positive"], n=10)
    for env in ("Hopper-v5", "HalfCheetah-v5"):
        l1 = g(env, "s18_seeds10_14", "reward", "l3_agree", "single")
        l2 = g(env, "s18_seeds10_14", "reward", "pets_l3_agree", "pets_min")
        if l1 is not None and l2 is not None and len(l1["seeds"]) == 5 == len(l2["seeds"]):
            out["s18"][env] = dict(persists=l1["ci95"][0] > 0, l1_npos=l1["n_positive"], l2=four_way(l2, 5))
    out["s17_beats"] = [e for e in ENVS3 if out["s17"].get(e, {}).get("reading") == "BEATS"]
    # 07 the control (stage 19, seeds 10-19): a second learned model in the physics' place
    out["control"] = {}
    for env in ENVS3:
        r = g(env, "seeds10_19", "reward", "l3_agree", "twin_agree")
        assert len(r["seeds"]) == 10 and four_way(r, 9) == "MATCHES"  # S1: physics not separated from the control
        out["control"][env] = [mean_score(env, m, range(10, 20)) for m in ("single", "l3_agree", "twin_agree")]
    return out


def fine_print(res):
    """The fine print of the title card: what the footage is, and every outcome the scenes do not show."""
    lines = ["Concept video  ·  all footage: MuJoCo simulation  ·  imagined futures and outcomes are recordings from "
             "our experiments  ·  the walking quadruped is a concept shot",
             "Results: pre-registered tests against the same planner on the plain learned model, ten seeds per robot "
             "(five for the corrector on Ant and for the wrong-model tests)",
             "Not shown: a five-model ensemble scored by its most pessimistic member earns more reward on HalfCheetah "
             "and Ant, and TD-MPC2 on HalfCheetah  ·  failed tests are reported in the paper"]
    word = {"BEATS": "beats the ensemble alone on {}", "FAVOURS": "is ahead of it on {} in fewer than 9 of 10 seeds",
            "MATCHES": "is level with it on {}", "LOSES": "trails it on {}"}
    lines.append("Control: a second learned model in the physics' place earns as much reward on all three robots  ·  "
                 "a decision with the physics check takes 2.5 to 13 times as long")
    if len(res["s17"]) == 3:
        lines.append("Physics added to that ensemble: " + ", ".join(
            word[v["reading"]].format(PLAIN[e]) for e, v in res["s17"].items()))
    if len(res["s18"]) == 2:
        lines.append("Three times the data: " + ", ".join(
            f"the critic's gain {'persists' if v['persists'] else 'does not persist'} on {PLAIN[e]}"
            for e, v in res["s18"].items()) + "; physics added to the ensemble there: " + ", ".join(
            word[v["l2"]].format(PLAIN[e]) for e, v in res["s18"].items()))
    return lines


def ant_walk(seconds):
    """Concept shot: a scripted trot in the real simulator (parameters from a small search, 21 Nov)."""
    env = gym.make("Ant-v5")
    env.reset(seed=2)
    u = env.unwrapped
    w, Ah, Aa, off, lag = 7.217, 0.478, 0.674, 0.592, 3.739
    legs, ph = [(2, 3), (4, 5), (6, 7), (0, 1)], [0, np.pi, 0, np.pi]
    qs = [u.data.qpos.copy()]
    for k in range(int(seconds / u.dt) + 1):
        t = k * u.dt
        a = np.zeros(8)
        for leg, (hi, ai) in enumerate(legs):
            a[hi], a[ai] = Ah * np.sin(w * t + ph[leg]), off + Aa * np.sin(w * t + ph[leg] + lag)
        _, _, term, _, _ = env.step(np.clip(a, -1, 1))
        assert not term
        qs.append(u.data.qpos.copy())
    return np.array(qs), u.dt


def qlerp_free(q, t):
    """Interpolate a free-joint qpos (position, quaternion, joints) at fractional index t."""
    T = len(q) - 1
    t = float(np.clip(t, 0, T))
    j = min(int(t), T - 1)
    w = t - j
    out = (1 - w) * q[j] + w * q[j + 1]
    a, b = q[j, 3:7], q[j + 1, 3:7]
    b = b if np.dot(a, b) >= 0 else -b
    quat = (1 - w) * a + w * b
    out[3:7] = quat / np.linalg.norm(quat)
    return out


# ----------------------------------------------------------------------------- rendering
class Stage:
    """Offscreen renderer with a dark, foggy, glossy look (textures recoloured before the renderer exists).
    One live renderer per process: close() before opening another."""

    def __init__(self, env_name, fovy=40.0):
        m = gym.make(env_name).unwrapped.model
        robot = m.geom_bodyid > 0
        for t in range(m.ntex):
            adr, w_, h_, nc = m.tex_adr[t], m.tex_width[t], m.tex_height[t], m.tex_nchannel[t]
            px = np.zeros((h_, w_, nc), np.float64)
            if m.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                px[..., :3] = (5, 7, 11)
            elif m.tex_type[t] == mujoco.mjtTexture.mjTEXTURE_2D:  # floor tile: near black with a thin grid line
                px[..., :3] = (13, 15, 19)
                px[:2, :, :3] = px[:, :2, :3] = (40, 46, 56)
            else:
                px[..., :3] = 255
            m.tex_data[adr:adr + w_ * h_ * nc] = px.astype(np.uint8).ravel()
        m.geom_rgba[robot] = (0.80, 0.78, 0.74, 1.0)
        m.geom_rgba[~robot] = (1, 1, 1, 1)
        floor_mats = {int(i) for i in m.geom_matid[~robot] if i >= 0}
        for i in range(m.nmat):
            if i in floor_mats:
                m.mat_specular[i], m.mat_shininess[i], m.mat_reflectance[i] = 0.25, 0.4, 0.18
            else:
                m.mat_specular[i], m.mat_shininess[i], m.mat_reflectance[i] = 0.55, 0.7, 0.0
        m.light_mode[:] = mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM  # keeps the shadow map on the robot (no acne)
        m.light_diffuse[:] = (0.95, 0.88, 0.80)
        m.light_specular[:] = 0.4
        m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:], m.vis.headlight.specular[:] = 0.07, 0.22, 0.08
        m.vis.map.fogstart, m.vis.map.fogend, m.vis.map.haze = 1.5, 6.0, 0.4
        m.vis.rgba.fog[:] = (0.02, 0.028, 0.04, 1.0)
        m.vis.rgba.haze[:] = (0.06, 0.09, 0.13, 1.0)
        m.vis.quality.offsamples, m.vis.quality.shadowsize = 8, 4096
        m.vis.global_.fovy = fovy
        m.vis.global_.offwidth, m.vis.global_.offheight = 2048, 1200
        self.m, self.d, self.robot, self.fovy = m, mujoco.MjData(m), robot, fovy
        self.r = mujoco.Renderer(m, CH, W)
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def set(self, qpos):
        self.d.qpos[:] = qpos
        self.d.qvel[:] = 0
        mujoco.mj_forward(self.m, self.d)

    def shot(self, qpos, look, az, el, dist, mask=False):
        self.set(qpos)
        self.cam.lookat[:], self.cam.azimuth, self.cam.elevation, self.cam.distance = look, az, el, dist
        self.r.update_scene(self.d, self.cam)
        img = self.r.render().copy()
        if not mask:
            return img
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, self.cam)
        seg = self.r.render().copy()
        self.r.disable_segmentation_rendering()
        self.r.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
        ids, kinds = seg[..., 0], seg[..., 1]
        msk = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        msk[msk] = self.robot[ids[msk]]
        if mask == "ids":  # the robot geom under each pixel, -1 elsewhere
            return img, np.where(msk, ids, -1)
        return img, msk

    def project(self, P, look, az, el, dist, w=W, h=CH):
        """World point -> pixel for the free camera (MuJoCo convention: pos = lookat - distance * forward)."""
        a, e = np.radians(az), np.radians(el)
        f = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        pos = np.asarray(look) - dist * f
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        v = np.asarray(P) - pos
        s = (h / 2) / np.tan(np.radians(self.fovy) / 2)
        return w / 2 + s * (v @ right) / (v @ f), h / 2 - s * (v @ up) / (v @ f)

    def close(self):
        self.r.close()


_stage = {}


def stage(env_name, fovy=40.0):
    key = (env_name, fovy)
    if key not in _stage:
        for s in _stage.values():
            s.close()
        _stage.clear()
        _stage[key] = Stage(env_name, fovy)
    return _stage[key]


def holo(base, gimg, mask, color, k, alpha=0.6, glow=0.5):
    """Hologram ghost: tinted by the ghost render's shading, moving scanlines, and a soft glow."""
    out = base.astype(np.float32)
    lum = gimg.astype(np.float32).mean(-1, keepdims=True) / 255
    tint = np.array(color, np.float32) * (0.30 + 0.95 * lum)
    scan = (0.74 + 0.26 * (((np.arange(out.shape[0]) + k) // 3) % 2))[:, None, None].astype(np.float32)
    a = mask[..., None].astype(np.float32) * alpha * scan
    out = out * (1 - a) + tint * a
    small = Image.fromarray((mask * 255).astype(np.uint8)).resize((mask.shape[1] // 4, mask.shape[0] // 4),
                                                                   Image.BILINEAR)
    g = np.asarray(small.filter(ImageFilter.GaussianBlur(4)).resize((mask.shape[1], mask.shape[0]),
                                                                     Image.BILINEAR), np.float32) / 255
    out += glow * g[..., None] * np.array(color, np.float32) * (1 - 0.7 * mask[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def holo_lut(base, ids, lut, k, alpha=0.62, glow=0.5):
    """As holo(), but each robot geom gets its own colour (lut: one RGB row per geom); the robot is tinted where
    it stands."""
    mask = ids >= 0
    col = np.zeros(base.shape, np.float32)
    col[mask] = lut[ids[mask]]
    out = base.astype(np.float32)
    lum = out.mean(-1, keepdims=True) / 255
    scan = (0.74 + 0.26 * (((np.arange(out.shape[0]) + k) // 3) % 2))[:, None, None].astype(np.float32)
    a = mask[..., None].astype(np.float32) * alpha * scan
    out = out * (1 - a) + col * (0.30 + 0.95 * lum) * a
    h_, w_ = mask.shape
    small = Image.fromarray(col.astype(np.uint8)).resize((w_ // 4, h_ // 4), Image.BILINEAR)
    g = np.asarray(small.filter(ImageFilter.GaussianBlur(4)).resize((w_, h_), Image.BILINEAR), np.float32)
    out += glow * g * (1 - 0.7 * mask[..., None])
    return np.clip(out, 0, 255).astype(np.uint8)


def mass_color(f):
    """Diverging: lighter links cool, heavier links warm, the true mass neutral (the label carries the number)."""
    u = float(np.clip((f - 1.0) / 0.3, -1, 1))
    end = np.array(HEAVY if u > 0 else LIGHT, np.float32)
    return (1 - abs(u)) * np.array(NEUTRAL, np.float32) + abs(u) * end


def glow_layer(lay, radius=8):
    return Image.alpha_composite(lay.filter(ImageFilter.GaussianBlur(radius)), lay)


_yy, _xx = np.mgrid[0:CH, 0:W].astype(np.float32)
_r2 = ((_xx - W / 2) / (W / 2)) ** 2 + ((_yy - CH / 2) / (CH / 2)) ** 2
VIG = (1 - 0.38 * np.clip(_r2, 0, 2) ** 1.1).astype(np.float32)[..., None]
_grain = np.random.default_rng(7).normal(0, 1, (8, CH // 2, W // 2)).astype(np.float32)
TEAL, WARM = np.array([-0.25, 0.35, 0.55], np.float32), np.array([0.6, 0.25, -0.35], np.float32)


def grade(img, k, bright=1.0):
    x = img.astype(np.float32) / 255
    lum = x.mean(-1, keepdims=True)
    x = x + 0.07 * (1 - lum) ** 3 * TEAL + 0.06 * lum ** 2 * WARM
    x = np.clip(x, 0, 1)
    x = 0.72 * x + 0.28 * x * x * (3 - 2 * x)
    g = np.repeat(np.repeat(_grain[k % 8], 2, 0), 2, 1)[..., None]
    x = x * VIG * bright + 0.010 * g
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def spaced(dr, xy, text, f, fill, spacing=3, anchor="l"):
    """Letter-spaced text; anchor l, c or r on the x coordinate."""
    widths = [dr.textlength(c, font=f) + spacing for c in text]
    total = sum(widths) - spacing
    x = xy[0] - {"l": 0, "c": total / 2, "r": total}[anchor]
    for c, w_ in zip(text, widths):
        dr.text((x, xy[1]), c, font=f, fill=fill)
        x += w_
    return total


def rgba(c, a):
    return (int(c[0]), int(c[1]), int(c[2]), int(255 * max(0.0, min(1.0, a))))


# ----------------------------------------------------------------------------- scenes
class Ctx:
    def __init__(self, stats_path=STATS):
        self.hop, self.hc = probe("Hopper-v5"), probe("HalfCheetah-v5")
        self.cl_single = closed_rows("single", 0, 76)
        self.cl_l3 = closed_rows("l3", 0, 124)
        self.res = results(stats_path)
        self.ant, self.ant_dt = ant_walk(16.0)
        m = gym.make("Hopper-v5").unwrapped.model
        foot = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "foot_geom")
        self.mu = float(max(m.geom_friction[0, 0], m.geom_friction[foot, 0]))  # as robot_torch.py
        self.foot = foot
        # the stress test: the per-link factors of the wrong models, as wrong_model_env() in mbrl_compare.py draws
        # them (l3m12: every link x1.2; l3mr: one factor per link from default_rng(1000 + seed), here seed 10)
        self.m12 = np.full(m.nbody - 1, 1.2)
        self.mr = np.random.default_rng(1000 + 10).uniform(0.7, 1.3, m.nbody - 1)
        self.geom_body = m.geom_bodyid.copy()
        self.body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)]
        self.stills = make_stills(self)


def make_stills(c):
    """One still per robot for the result triptych (rendered once; the scene only zooms them)."""
    out = {}
    # the look point sits below each robot so it stands in the upper part of its panel, above the numbers
    for env, q, z, az, el, dist, fovy in [("Hopper-v5", c.cl_l3[40], 0.20, 118, -5, 4.3, 40.0),
                                         ("HalfCheetah-v5", c.hc["real"][c.hc["T"] // 2], 0.02, 122, -9, 2.9, 40.0),
                                         ("Ant-v5", c.ant[150], -0.12, 140, -14, 5.6, 28.0)]:
        s = stage(env, fovy)
        y = q[1] if env == "Ant-v5" else 0.0
        img = s.shot(q, [q[0], y, z], az, el, dist)
        x0 = (W - 700) // 2
        out[env] = img[:, x0:x0 + 700].copy()
    return out


def hud(ov, x, y, label, value, color, a):
    dr = ImageDraw.Draw(ov)
    spaced(dr, (x, y), label, font("bahn", 21), rgba(DIM, a), 4, "r")
    dr.text((x, y + 22), value, font=font("light", 60), fill=rgba(color, a), anchor="ra")


def scene_open(c, t, k):
    s = stage("Hopper-v5")
    q = c.cl_l3[0]
    look = [q[0], 0, 0.9]
    img = s.shot(q, look, 128 - 10 * ease(t / 7), -2 - 3 * ease(t / 7), 3.4 - 0.9 * ease(t / 7))
    return grade(img, k, bright=0.25 + 0.75 * ease((t - 0.3) / 3.0)), None


def scene_ask(c, t, k):
    s = stage("Hopper-v5")
    rows = c.cl_l3
    idx = min(t / 7.0 * 118, 118)  # 118 real steps (0.94 s) slowed to 7 s
    q = lerp(rows, idx)
    xs = np.array([lerp(rows, j)[0] for j in np.linspace(0, 118, 30)])
    look = [np.interp(idx, np.linspace(0, 118, 30), np.convolve(xs, np.ones(5) / 5, "same")), 0, 0.85]
    img = s.shot(q, look, 98 - 8 * ease(t / 7), -6, 2.6)
    return grade(img, k), None


def problem_frame(c, p, env, t, dur, k, look_z, az, el, dist):
    s = stage(env)
    tt = np.clip((t - 0.8) / (dur - 2.0), 0, 1) * p["T"]  # hold, play the plan slowly, hold
    qr = lerp(p["real"], tt)
    look = [qr[0] + 0.25, 0, look_z]
    base = s.shot(qr, look, az, el, dist)
    gimg, msk = s.shot(lerp(p["raw"], tt), look, az, el, dist, mask=True)
    img = grade(holo(base, gimg, msk, CYAN, k), k)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    a = window(t, 0.3, dur + 5)
    imag, real = np.interp(tt, np.arange(p["T"] + 1), p["ret_raw"]), np.interp(tt, np.arange(p["T"] + 1), p["ret_real"])
    hud(ov, W - 90, 70, "IMAGINED RETURN", f"{imag:+.1f}", CYAN, a)
    hud(ov, W - 90, 190, "REAL RETURN", f"{real:+.1f}", TEXT, a)
    hud(ov, W - 90, 310, "UNREAL GAP", f"{imag - real:+.1f}", RED, a)
    dr = ImageDraw.Draw(ov)
    dr.rectangle([90, 60, 108, 78], fill=rgba(CYAN, a))
    dr.text((122, 54), "imagined by the learned model", font=font("semi", 26), fill=rgba(TEXT, a))
    dr.rectangle([90, 100, 108, 118], fill=rgba((205, 200, 192), a))
    dr.text((122, 94), "what really happens", font=font("semi", 26), fill=rgba(TEXT, a))
    return img, ov


def scene_problem_hop(c, t, k):
    return problem_frame(c, c.hop, "Hopper-v5", t, 11.0, k, 0.72, 90, -6, 3.3)


def scene_problem_hc(c, t, k):
    return problem_frame(c, c.hc, "HalfCheetah-v5", t, 6.0, k, 0.32, 90, -8, 4.3)


def scene_idea(c, t, k):
    s = stage("Hopper-v5")
    p = c.hop
    zs = []
    for j in range(p["T"] + 1):
        s.set(p["real"][j])
        zs.append(s.d.geom_xpos[c.foot][2])
    j0 = int(np.argmin(zs))
    q = p["real"][j0]
    s.set(q)
    P0 = np.array([s.d.geom_xpos[c.foot][0], s.d.geom_xpos[c.foot][1], 0.0])
    az, el, dist = 62 + 40 * ease(t / 13), -6 + 3 * ease(t / 13), 3.0 - 0.4 * ease(t / 13)
    look = [P0[0] + 0.2, 0, 0.5]
    img = grade(s.shot(q, look, az, el, dist), k)
    h = 0.26
    ring = [P0 + [h * c.mu * np.cos(u), h * c.mu * np.sin(u), h] for u in np.linspace(0, 2 * np.pi, 64)]
    pts = np.array([s.project(P, look, az, el, dist) for P in [P0] + ring])
    a = window(t, 1.2, 30, 1.2)
    lay = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(lay)
    hull = pts[ConvexHull(pts).vertices]
    dr.polygon([tuple(x) for x in hull], fill=rgba(GOLD, 0.16 * a))
    dr.line([tuple(x) for x in pts[1:]] + [tuple(pts[1])], fill=rgba(GOLD, 0.95 * a), width=3)
    left, right = pts[1:][np.argmin(pts[1:, 0])], pts[1:][np.argmax(pts[1:, 0])]
    dr.line([tuple(pts[0]), tuple(left)], fill=rgba(GOLD, 0.95 * a), width=3)
    dr.line([tuple(pts[0]), tuple(right)], fill=rgba(GOLD, 0.95 * a), width=3)
    b = window(t, 3.0, 30, 1.0)  # the ground impulse: a push from below, inside the cone
    tip = s.project(P0 + [0.07, 0, 0.24], look, az, el, dist)
    dr.line([tuple(pts[0]), tip], fill=rgba(TEXT, b), width=5)
    v = np.array(tip) - pts[0]
    v /= np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    dr.polygon([tuple(np.array(tip) + 18 * v), tuple(np.array(tip) + 9 * n), tuple(np.array(tip) - 9 * n)],
               fill=rgba(TEXT, b))
    glow = lay.filter(ImageFilter.GaussianBlur(8))
    ov = Image.alpha_composite(glow, lay)
    d2 = ImageDraw.Draw(ov)
    lx, ly = right[0] + 30, right[1] - 10
    spaced(d2, (lx, ly), "ADMISSIBLE GROUND IMPULSES", font("bahn", 22), rgba(GOLD, a), 4)
    d2.text((lx, ly + 30), f"push only, friction coefficient {c.mu:.0f}", font=font("semi", 24),
            fill=rgba(TEXT, 0.8 * a))
    return img, ov


def check_frame(c, p, env, t, dur, k, look_z, el, dist, removed_txt):
    s = stage(env)
    tt = np.clip((t - 0.8) / (dur - 2.0), 0, 1) * p["T"]
    qr = lerp(p["real"], tt)
    look = [qr[0] + 0.1, 0, look_z]
    pw, gap = 924, 24
    canvas = np.zeros((CH, W, 3), np.uint8)
    base = s.shot(qr, look, 90, el, dist)
    for side, (key, col) in enumerate([("raw", CYAN), ("dep", GREEN)]):
        gimg, msk = s.shot(lerp(p[key], tt), look, 90, el, dist, mask=True)
        im = holo(base, gimg, msk, col, k)
        x0 = (W - pw) // 2
        canvas[:, gap + side * (pw + gap): gap + side * (pw + gap) + pw] = im[:, x0:x0 + pw]
    img = grade(canvas, k)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    a = window(t, 0.3, dur + 5)
    imag = {key: np.interp(tt, np.arange(p["T"] + 1), p[f"ret_{key}"]) for key in ("raw", "dep", "real")}
    for side, (key, col, title) in enumerate([("raw", CYAN, "LEARNED MODEL ALONE"),
                                              ("dep", GREEN, f"LEARNED MODEL + {NAME.upper()}")]):
        x0 = gap + side * (pw + gap)
        spaced(dr, (x0 + 30, 34), title, font("bahn", 24), rgba(col, a), 4)
        spaced(dr, (x0 + 30, CH - 128), "IMAGINED", font("bahn", 20), rgba(DIM, a), 4)
        dr.text((x0 + 30, CH - 104), f"{imag[key]:+.1f}", font=font("light", 58), fill=rgba(col, a))
        spaced(dr, (x0 + 260, CH - 128), "REAL", font("bahn", 20), rgba(DIM, a), 4)
        dr.text((x0 + 260, CH - 104), f"{imag['real']:+.1f}", font=font("light", 58), fill=rgba(TEXT, a))
        spaced(dr, (x0 + 470, CH - 128), "UNREAL GAP", font("bahn", 20), rgba(DIM, a), 4)
        dr.text((x0 + 470, CH - 104), f"{imag[key] - imag['real']:+.1f}", font=font("light", 58),
                fill=rgba(RED if key == "raw" else GREEN, a))
    return img, ov


def scene_check_hop(c, t, k):
    return check_frame(c, c.hop, "Hopper-v5", t, 9.0, k, 0.62, -6, 3.4, "")


def scene_check_hc(c, t, k):
    return check_frame(c, c.hc, "HalfCheetah-v5", t, 7.0, k, 0.22, -8, 4.4, "")


def backdrop(c, t, k, dur, bright=0.4, blur=10, az0=75, daz=20):
    """The recorded closed-loop Hopper run, dimmed and blurred behind the data scenes."""
    s = stage("Hopper-v5")
    q = lerp(c.cl_l3, (t / dur) * 118)
    img = s.shot(q, [q[0], 0, 0.85], az0 + daz * ease(t / dur), -4, 3.0)
    return Image.fromarray(grade(img, k, bright=bright)).filter(ImageFilter.GaussianBlur(blur))


TW_X0, TW_X1, TW_LIM = 380, 1600, 125.0  # chart: change in over-optimism, -125% .. +125%


def tx(v):
    return TW_X0 + (v + TW_LIM) / (2 * TW_LIM) * (TW_X1 - TW_X0)


def scene_twist(c, t, k, dur=20.0):
    bg = backdrop(c, t, k, dur, bright=0.32, blur=12, az0=60, daz=30)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    # part 1 (0.3-5.6 s): the critic's rule, the trusted score is the lower of the two evaluators
    a1 = window(t, 0.3, 5.6)
    if a1 > 0:
        x0, y0, L = 600, 230, 760
        grow, shrink = ease((t - 0.6) / 1.4), ease((t - 2.4) / 1.2)
        for j, (name, col, frac) in enumerate([("LEARNED MODEL", CYAN, 0.92), (f"PHYSICS ({NAME.upper()})", GREEN, 0.58)]):
            y = y0 + 90 * j
            spaced(dr, (x0 - 30, y + 6), name, font("bahn", 22), rgba(DIM, a1), 4, "r")
            dr.rounded_rectangle([x0, y, x0 + L * frac * grow, y + 34], 6, fill=rgba(col, 0.85 * a1))
        y = y0 + 200
        spaced(dr, (x0 - 30, y + 6), "TRUSTED SCORE", font("bahn", 22), rgba(TEXT, a1), 4, "r")
        frac = 0.92 - (0.92 - 0.58) * shrink
        dr.rounded_rectangle([x0, y, x0 + L * frac * grow, y + 34], 6, fill=rgba(TEXT, 0.95 * a1))
        if shrink > 0.5:
            dr.text((x0 + L * 0.58 + 24, y - 2), "the lower of the two", font=font("semi", 28),
                    fill=rgba(TEXT, a1 * (shrink - 0.5) * 2))
    # part 2 (from 5.8 s): one dot per seed, corrector (rings) then critic (filled)
    a2 = window(t, 5.8, dur + 5, 0.8) * (1 - 0.78 * ease((t - 15.2) / 0.9))
    if a2 > 0:
        top, axis_y = 128, 640
        zx = tx(0)
        spaced(dr, (zx, top - 44), "PLAIN LEARNED MODEL", font("bahn", 20), rgba(DIM, a2), 4, "c")
        for y in range(top, axis_y, 14):
            dr.line([(zx, y), (zx, y + 7)], fill=rgba(TEXT, 0.45 * a2), width=2)
        dr.line([(TW_X0, axis_y), (TW_X1, axis_y)], fill=rgba(DIM, 0.6 * a2), width=1)
        for v in (-100, -50, 0, 50, 100):
            dr.line([(tx(v), axis_y), (tx(v), axis_y + 8)], fill=rgba(DIM, 0.8 * a2), width=1)
            dr.text((tx(v), axis_y + 14), f"{v:+d}%" if v else "0", font=font("semi", 20), fill=rgba(DIM, a2),
                    anchor="ma")
        ya = axis_y + 59  # arrow heads drawn (the label font has no arrow glyphs)
        dr.polygon([(TW_X0, ya), (TW_X0 + 12, ya - 7), (TW_X0 + 12, ya + 7)], fill=rgba(TEXT, 0.85 * a2))
        dr.polygon([(TW_X1, ya), (TW_X1 - 12, ya - 7), (TW_X1 - 12, ya + 7)], fill=rgba(TEXT, 0.85 * a2))
        spaced(dr, (TW_X0 + 22, axis_y + 48), "LESS OVER-OPTIMISTIC", font("bahn", 20), rgba(TEXT, 0.85 * a2), 4)
        spaced(dr, (TW_X1 - 22, axis_y + 48), "MORE OVER-OPTIMISTIC", font("bahn", 20), rgba(TEXT, 0.85 * a2), 4,
               "r")
        dr.text((zx, axis_y + 84), "per seed: the planner's imagined minus real return, against the same planner "
                "on the plain model (% of its mean)", font=font("semi", 20), fill=rgba(DIM, 0.9 * a2), anchor="ma")
        # legend, top left
        dr.ellipse([TW_X0, 34, TW_X0 + 18, 52], outline=rgba(GOLD, a2), width=3)
        dr.text((TW_X0 + 30, 28), "corrector: rewrites every prediction", font=font("semi", 24), fill=rgba(TEXT, a2))
        dr.ellipse([TW_X0 + 520, 34, TW_X0 + 538, 52], fill=rgba(GREEN, a2))
        dr.text((TW_X0 + 550, 28), "critic: trusts the lower of model and physics", font=font("semi", 24),
                fill=rgba(TEXT, a2))
        dots = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dots)
        for r_i, env in enumerate(ENVS3):
            yc = 214 + 166 * r_i
            spaced(dr, (90, yc - 14), SHORT[env], font("bahn", 26), rgba(TEXT, a2), 5)
            for key, dy, col, t0, ring, word in [("l3", -30, GOLD, 6.3, True, "more"),
                                                 ("l3_agree", 30, GREEN, 11.2, False, "less")]:
                vals = c.res["twist"][env][key]
                dr.text((TW_X0 - 16, yc + dy - 13), "corrector" if ring else "critic", font=font("semi", 20),
                        fill=rgba(DIM, a2), anchor="ra")
                dr.line([(TW_X0, yc + dy), (TW_X1, yc + dy)], fill=rgba(DIM, 0.18 * a2), width=1)
                landed = 0
                for j, v in enumerate(vals):
                    p = ease((t - t0 - 0.45 * r_i - 0.09 * j) / 0.9)
                    if p <= 0:
                        continue
                    landed += p >= 1
                    x, rad = zx + (tx(v) - zx) * p, 10
                    box = [x - rad, yc + dy - rad, x + rad, yc + dy + rad]
                    if ring:
                        dd.ellipse(box, outline=rgba(col, a2), width=3)
                    else:
                        dd.ellipse(box, fill=rgba(col, 0.92 * a2))
                if landed == len(vals):
                    cnt = sum(v > 0 for v in vals) if ring else sum(v < 0 for v in vals)
                    b = ease((t - t0 - 0.45 * r_i - 0.09 * len(vals) - 0.9) / 0.5)
                    dr.text((TW_X1 + 22, yc + dy - 14), f"{cnt} of {len(vals)} {word}", font=font("semi", 24),
                            fill=rgba(TEXT, a2 * b))
        ov = Image.alpha_composite(ov, glow_layer(dots, 7))
        dr = ImageDraw.Draw(ov)
    # part 3 (from 15.4 s): the count
    a3 = window(t, 15.4, dur + 5, 0.9)
    if a3 > 0:
        n = c.res["less"]
        shown = int(round(n * ease((t - 15.4) / 1.3)))
        big = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
        bd = ImageDraw.Draw(big)
        bd.text((W // 2, 170), f"{shown} / {n}", font=font("light", 230), fill=rgba(GREEN, a3), anchor="ma")
        ov = Image.alpha_composite(ov, glow_layer(big, 14))
        dr = ImageDraw.Draw(ov)
        dr.text((W // 2, 470), "runs less over-optimistic with the physics as a critic", font=font("light", 44),
                fill=rgba(TEXT, a3), anchor="ma")
        spaced(dr, (W // 2, 548), "3 ROBOTS  ·  10 SEEDS EACH  ·  TESTS FIXED BEFORE THE RUNS", font("bahn", 22),
               rgba(DIM, a3), 5, "c")
    return np.asarray(bg), ov


def scene_result(c, t, k, dur=12.0):
    pw, gap = 590, 24
    x0 = (W - 3 * pw - 2 * gap) // 2
    canvas = np.zeros((CH, W, 3), np.uint8)
    z = 1.0 + 0.07 * ease(t / dur)
    for j, env in enumerate(ENVS3):
        st = Image.fromarray(c.stills[env])
        cw, chh = pw / z, CH / z
        cx, cy = st.width / 2, st.height / 2 - 10 * j * ease(t / dur)
        panel = np.asarray(st.crop((int(cx - cw / 2), int(cy - chh / 2), int(cx + cw / 2), int(cy + chh / 2)))
                           .resize((pw, CH), Image.BICUBIC), np.float32)
        fade = (1 - 0.72 * np.clip((np.arange(CH) - CH * 0.42) / (CH * 0.5), 0, 1))[:, None, None]  # text ground
        a = ease((t - 0.2 - 0.3 * j) / 1.0)
        canvas[:, x0 + j * (pw + gap): x0 + j * (pw + gap) + pw] = (panel * fade * a).astype(np.uint8)
    img = grade(canvas, k)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    big = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    bd = ImageDraw.Draw(big)
    for j, env in enumerate(ENVS3):
        gain, npos, n = c.res["gain"][env]
        cx = x0 + j * (pw + gap) + pw // 2
        a = ease((t - 0.6 - 0.3 * j) / 0.8) * window(t, 0, dur + 5)
        spaced(dr, (cx, 36), SHORT[env], font("bahn", 26), rgba(TEXT, a), 6, "c")
        p = ease((t - 1.8 - 0.45 * j) / 1.6)
        if p > 0:
            bd.text((cx, CH - 360), f"+{gain * p:.0f}%", font=font("light", 128), fill=rgba(GREEN, a), anchor="ma")
            dr.text((cx, CH - 206), "more real reward\nthan the plain model", font=font("semi", 28),
                    fill=rgba(TEXT, a * p), anchor="ma", align="center", spacing=6)
            b = ease((t - 3.4 - 0.45 * j) / 0.8)
            spaced(dr, (cx, CH - 112), f"{npos} OF {n} SEEDS", font("bahn", 24), rgba(DIM, a * b), 5, "c")
    ov = Image.alpha_composite(ov, glow_layer(big, 10))
    dr = ImageDraw.Draw(ov)
    a = window(t, 5.0, dur + 5, 0.8)
    dr.text((W // 2, CH - 52), "The critic (agreement scoring) against the same planner on the plain learned model  ·  "
            "mean reward per step, last 800 steps  ·  seeds 10–19", font=font("semi", 21), fill=rgba(DIM, a),
            anchor="ma")
    return img, ov


def scene_stress(c, t, k, dur=12.0):
    s = stage("Hopper-v5")
    q = lerp(c.cl_l3, 10 + (t / dur) * 90)
    look = [q[0] + 0.55, 0, 0.78]
    az, el, dist = 90 - 18 * ease(t / dur), -4, 3.1
    base, ids = s.shot(q, look, az, el, dist, mask="ids")
    ph = ease((t - 5.6) / 1.0)  # 0: every link x1.2 (l3m12); 1: one factor per link (l3mr, seed 10)
    f = (1 - ph) * c.m12 + ph * c.mr
    lut = np.array([mass_color(f[b - 1]) if b > 0 else NEUTRAL for b in c.geom_body], np.float32)
    img = grade(holo_lut(base, ids, lut, k), k)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    a = window(t, 0.5, dur + 5)
    # labels: one per link, in a column to the right of the robot, each with a leader line
    pts = [s.project(s.d.xipos[b], look, az, el, dist) for b in range(1, len(f) + 1)]
    col_x = max(p[0] for p in pts) + 150
    ys = [p[1] for p in pts]
    for b in range(1, len(ys)):  # keep labels at least 64 px apart, top to bottom
        ys[b] = max(ys[b], ys[b - 1] + 64)
    for b, ((px, py), ly) in enumerate(zip(pts, ys)):
        dr.ellipse([px - 5, py - 5, px + 5, py + 5], fill=rgba(TEXT, a))
        dr.line([(px, py), (col_x - 70, ly), (col_x - 12, ly)], fill=rgba(TEXT, 0.6 * a), width=2)
        dr.text((col_x, ly - 30), f"{100 * (f[b] - 1):+.0f}%", font=font("light", 48),
                fill=rgba(mass_color(f[b]), a))
        dr.text((col_x + 132, ly - 14), c.body_names[b], font=font("semi", 22), fill=rgba(DIM, a))
    spaced(dr, (90, 44), "THE PHYSICS IS BUILT FROM A WRONG ROBOT MODEL", font("bahn", 22), rgba(GOLD, a), 4)
    for txt, w0, w1 in [("every link and its inertia 20% too heavy", 0.0, 5.4),
                        ("each link off by its own random factor, up to 30% (one of the five draws)", 6.0, dur + 5)]:
        b = window(t, max(w0, 0.6), w1, 0.5)
        if b > 0:
            dr.text((90, 76), txt, font=font("semi", 26), fill=rgba(TEXT, b * a))
    dr.text((90, 112), "mass error per link:", font=font("semi", 22), fill=rgba(DIM, a))
    for j, (lab, colr) in enumerate([("lighter", LIGHT), ("true", NEUTRAL), ("heavier", HEAVY)]):
        dr.ellipse([300 + 130 * j, 118, 316 + 130 * j, 134], fill=rgba(colr, a))
        dr.text((324 + 130 * j, 112), lab, font=font("semi", 22), fill=rgba(TEXT, a))
    less, more, n = c.res["stress"]
    big = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    bd = ImageDraw.Draw(big)
    for j, (num, txt) in enumerate([(less, "runs still less\nover-optimistic"), (more, "runs still earn\nmore reward")]):
        b = window(t, 6.6 + 0.6 * j, dur + 5, 0.8)
        if b > 0:
            y = 190 + 250 * j
            bd.text((1620, y), f"{num} / {n}", font=font("light", 110), fill=rgba(GREEN, b), anchor="ma")
            dr.multiline_text((1620, y + 132), txt, font=font("semi", 28), fill=rgba(TEXT, b), anchor="ma",
                              align="center", spacing=6)
    ov = Image.alpha_composite(ov, glow_layer(big, 10))
    dr = ImageDraw.Draw(ov)
    b = window(t, 7.6, dur + 5, 0.8)
    dr.text((W // 2, CH - 52), "Hopper and HalfCheetah, two wrong models, five seeds each; the simulated robot itself "
            "is unchanged. The motion shown is the recorded run of the true model.", font=font("semi", 21),
            fill=rgba(DIM, b), anchor="ma")
    return img, ov


def scene_control(c, t, k, dur=14.0):
    """Stage 19: reward per step of the plain model, the physics critic and a second learned model as critic."""
    bg = backdrop(c, t, k, dur, bright=0.34, blur=12, az0=100, daz=-25)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    a = window(t, 0.4, dur + 5)
    spaced(dr, (W // 2, 40), "THE CONTROL: SWAP THE PHYSICS FOR A SECOND LEARNED MODEL", font("bahn", 26),
           rgba(GOLD, a), 5, "c")
    base_y, top_y, bw, gap = 560, 170, 120, 30
    cols = [("plain\nmodel", DIM), ("physics\ncritic", GREEN), ("2nd model\ncritic", CYAN)]
    for j, env in enumerate(ENVS3):
        vals = c.res["control"][env]
        cx = W // 2 + (j - 1) * 580
        spaced(dr, (cx, 104), SHORT[env], font("bahn", 26), rgba(TEXT, a), 6, "c")
        dr.line([(cx - 230, base_y), (cx + 230, base_y)], fill=rgba(DIM, 0.6 * a), width=1)
        for i, ((lab, col), v) in enumerate(zip(cols, vals)):
            p = ease((t - (1.0, 2.2, 6.0)[i] - 0.3 * j) / 1.2)
            if p <= 0:
                continue
            x = cx + (i - 1) * (bw + gap) - bw // 2
            h = (base_y - top_y - 50) * v / max(vals) * p
            dr.rounded_rectangle([x, base_y - h, x + bw, base_y], 6, fill=rgba(col, 0.88 * a))
            dr.text((x + bw // 2, base_y - h - 44), f"{v * p:.2f}", font=font("semi", 30), fill=rgba(TEXT, a * p),
                    anchor="ma")
            dr.multiline_text((x + bw // 2, base_y + 14), lab, font=font("semi", 22), fill=rgba(TEXT, a * p),
                              anchor="ma", align="center", spacing=4)
    b = window(t, 8.6, dur + 5, 0.8)
    dr.text((W // 2, CH - 52), "Real reward per step, mean of seeds 10–19. Declared before the runs: on no robot is "
            "the physics critic separated from the second-model critic (95% interval includes zero).",
            font=font("semi", 21), fill=rgba(DIM, b), anchor="ma")
    return np.asarray(bg), ov


def scene_usecase(c, t, k):
    s = stage("Ant-v5", fovy=28.0)
    i = (t + 1.0) / c.ant_dt
    q = qlerp_free(c.ant, i)
    fut = qlerp_free(c.ant, i + 1.4 / c.ant_dt)
    xs = np.array([qlerp_free(c.ant, j)[:2] for j in np.arange(max(0, i - 20), i + 1)])
    look = [*xs.mean(0) * 0.3 + q[:2] * 0.7, 0.35]
    vel = (qlerp_free(c.ant, i + 4)[:2] - qlerp_free(c.ant, i - 4)[:2])
    heading = np.degrees(np.arctan2(vel[1], vel[0]))
    az = heading + 115 - 25 * ease(t / 14)
    base = s.shot(q, look, az, -5, 4.2 - 0.6 * ease(t / 14))
    gimg, msk = s.shot(fut, look, az, -5, 4.2 - 0.6 * ease(t / 14), mask=True)
    img = grade(holo(base, gimg, msk, GREEN, k, alpha=0.45, glow=0.45), k)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    a = window(t, 0.5, 20)
    spaced(dr, (W - 70, 40), "CONCEPT", font("bahn", 24), rgba(GOLD, a), 6, "r")
    dr.rectangle([90, CH - 72, 108, CH - 54], fill=rgba(GREEN, a))
    dr.text((122, CH - 78), "the future it chooses to trust", font=font("semi", 26), fill=rgba(TEXT, a))
    return img, ov


def scene_title(c, t, k):
    img = np.zeros((CH, W, 3), np.uint8)
    ov = Image.new("RGBA", (W, CH), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    a = window(t, 0.6, 9.6, 1.2)
    spaced(dr, (W // 2, CH // 2 - 120), NAME.upper(), font("light", 120), rgba(TEXT, a), 26, "c")
    b = window(t, 1.6, 9.6, 1.0)
    dr.text((W // 2, CH // 2 + 62), "A physics critic for learned world models, and the control it has to beat", font=font("light", 40),
            fill=rgba(TEXT, 0.9 * b), anchor="ma")
    lw = 260 * ease((t - 1.0) / 1.5)
    dr.line([(W // 2 - lw, CH // 2 + 40), (W // 2 + lw, CH // 2 + 40)], fill=rgba(GOLD, 0.8 * b), width=2)
    f = window(t, 2.4, 20, 1.0)
    lines = fine_print(c.res)
    y = CH - 40 - 32 * len(lines)
    for line in lines:
        dr.text((W // 2, y), line, font=font("semi", 20), fill=rgba(DIM, f), anchor="ma")
        y += 32
    return img, ov


# (start, duration, function, top-left tag, chapter, captions as (t0, t1, text)); starts are filled in here
def timeline(c):
    hop_rm, hc_rm = round(100 * c.hop["removed"]), round(100 * c.hc["removed"])
    slow = lambda p, seconds: seconds / (p["T"] * p["dt"])  # the plan plays over (scene length - 2 s)
    r = c.res
    less, more, n = r["stress"]
    up_names = "two of three robots"
    segs = [
        (7, scene_open, "", "", [(1.2, 6.4, "Robots are beginning to learn by imagining.")]),
        (7, scene_ask, "RECORDED RUN  ·  HOPPER  ·  SLOWED 7×", "",
         [(0.5, 6.5, "Before every move, a planner asks a learned world model:\nwhat happens if I do this?")]),
        (11, scene_problem_hop, f"RECORDED PLAN  ·  HOPPER  ·  SLOWED {slow(c.hop, 9.0):.0f}×", "01   THE PROBLEM",
         [(0.6, 5.4, "But a learned model can imagine futures the body could never make real,"),
          (5.8, 10.5, "and a planner, searching for the best future, finds exactly those.")]),
        (6, scene_problem_hc, f"RECORDED PLAN  ·  HALFCHEETAH  ·  SLOWED {slow(c.hc, 4.0):.0f}×", "01   THE PROBLEM",
         [(0.5, 5.5, "Here it imagines a run forward. In reality the robot slides back.")]),
        (13, scene_idea, "HOPPER  ·  ONE INSTANT OF THE SAME PLAN", "02   THE IDEA",
         [(0.6, 6.2, f"{NAME} adds what the robot already knows about itself:"),
          (6.6, 12.4, "given the torques it commands, its own mass and joints fix its next motion,\nup to a ground "
                      "that can only push, within friction.")]),
        (9, scene_check_hop, f"RECORDED PLAN  ·  HOPPER  ·  SLOWED {slow(c.hop, 7.0):.0f}×", "03   THE CORRECTOR",
         [(0.5, 8.5, "Used as a corrector, it rewrites every imagined step\nto what the body can do with those "
                     "torques.")]),
        (7, scene_check_hc, f"RECORDED PLAN  ·  HALFCHEETAH  ·  SLOWED {slow(c.hc, 5.0):.0f}×", "03   THE CORRECTOR",
         [(0.5, 6.5, f"Across all recorded plans it removes {hop_rm}% (Hopper) and {hc_rm}% (HalfCheetah)\nof the "
                     f"return that never happens.")]),
        (20, scene_twist, "PRE-REGISTERED TESTS  ·  3 ROBOTS  ·  10 SEEDS EACH", "04   CORRECTOR OR CRITIC?",
         [(0.4, 5.4, "Or use the physics as a critic: trust a plan only as far as\nthe learned model and the physics "
                     "agree."),
          (5.9, 10.9, f"As a corrector inside the planner, it made the planner more over-optimistic\non {up_names}."),
          (11.1, 15.1, "As a critic, it made it less over-optimistic. On every robot, in every run."),
          (15.6, 19.6, "Same physics, opposite effect. What matters is the job it is given.")]),
        (12, scene_result, "PRE-REGISTERED TESTS  ·  SEEDS 10–19", "05   THE RESULT",
         [(0.4, 6.0, f"Fooled less, the planner earns more real reward: in {r['more']} of 30 runs."),
          (6.4, 11.6, "But is that the physics, or just having a second opinion?")]),
        (12, scene_stress, "HOPPER  ·  THE WRONG MODELS TESTED, SHOWN AS COLOUR", "06   THE STRESS TEST",
         [(0.4, 5.6, "And if the robot's model file is wrong?\nWe built the physics with masses off by up to 30%."),
          (6.0, 11.6, f"It still works: less over-optimistic in {less} of {n} runs, more reward in {more} of {n}.")]),
    ]
    segs.append((14, scene_control, "PRE-REGISTERED CONTROL  ·  STAGE 19  ·  SEEDS 10–19", "07   THE CONTROL",
                 [(0.4, 5.6, "So we ran a control, declared in advance: replace the physics\nwith a second learned "
                             "model and keep the same rule."),
                  (6.0, 13.4, "It earns as much reward on every robot. The gain comes from a second\nopinion, not "
                              "from physics. That is the baseline to beat.")]))
    chap = 8
    segs += [
        (13, scene_usecase, "SCRIPTED GAIT  ·  ANT  ·  MUJOCO", f"0{chap}   WHERE IT MATTERS",
         [(0.6, 6.4, "Picture a legged robot sent to a new site:\na warehouse floor, a collapsed building, "
                     "another planet."),
          (6.8, 12.6, "Which second opinion should it trust: its own physics, or another\nlearned model? "
                      "We give the test, and report where physics falls short.")]),
        (10, scene_title, "", "", []),
    ]
    out, t0 = [], 0.0
    for (dur, fn, tag, chp, caps) in segs:
        out.append((t0, dur, fn, tag, chp, caps))
        t0 += dur
    return out


def compose(c, segs, gt, k):
    for (t0, dur, fn, tag, chap, caps) in segs:
        if t0 <= gt < t0 + dur:
            break
    t = gt - t0
    img, ov = fn(c, t, k)
    frame = Image.new("RGB", (W, H), (0, 0, 0))
    pic = Image.fromarray(img).convert("RGBA")
    if ov is not None:
        pic = Image.alpha_composite(pic, ov)
    env = window(t, 0.0, dur, 0.5) if fn is not scene_open else ease((dur - t) / 0.5)
    pic = Image.fromarray((np.asarray(pic.convert("RGB"), np.float32) * env).astype(np.uint8))
    frame.paste(pic, (0, BAR))
    dr = ImageDraw.Draw(frame)
    ta = window(t, 0.4, dur - 0.2, 0.6)
    if tag:
        spaced(dr, (90, BAR // 2 - 10), tag, font("bahn", 20), tuple(int(v * ta) for v in DIM), 4)
    if chap:
        spaced(dr, (W - 90, BAR // 2 - 10), chap, font("bahn", 20), tuple(int(v * ta) for v in GOLD), 5, "r")
    for (c0, c1, text) in caps:
        a = window(t, c0, c1)
        if a > 0:
            lines = text.split("\n")
            y = H - BAR // 2 - 24 * len(lines)
            for line in lines:
                dr.text((W // 2, y), line, font=font("light", 38), fill=tuple(int(v * a) for v in TEXT), anchor="ma")
                y += 48
    return frame


# ----------------------------------------------------------------------------- soundtrack
def soundtrack(path, dur, hits, soft_hits, risers=((56.0, 60.0),), sr=48000):
    rng = np.random.default_rng(3)
    t = np.arange(int(dur * sr)) / sr
    out = np.zeros((len(t), 2))
    chords = [[110.00, 130.81, 164.81, 220.00], [87.31, 130.81, 174.61, 220.00],
              [130.81, 164.81, 196.00, 261.63], [98.00, 146.83, 196.00, 246.94]]  # Am F C G
    seg = 12.0
    for k in range(int(dur // seg) + 2):
        t0, t1 = k * seg - 3, k * seg + seg + 3
        sl = (t >= t0) & (t < t1)
        tt = t[sl]
        env = np.sin(np.pi * (tt - t0) / (t1 - t0)) ** 2
        for f in chords[k % 4]:
            for det, pan in ((-0.003, 0.25), (0.0, 0.5), (0.003, 0.75)):
                ph = rng.uniform(0, 2 * np.pi, 2)
                lfo = 1 + 0.25 * np.sin(2 * np.pi * 0.11 * tt + ph[0])
                s = (np.sin(2 * np.pi * f * (1 + det) * tt + ph[1]) + 0.22 * np.sin(4 * np.pi * f * (1 + det) * tt)) * lfo
                out[sl, 0] += 0.05 * env * s * (1 - pan)
                out[sl, 1] += 0.05 * env * s * pan
    b, a = butter(2, 1400 / (sr / 2))
    out = lfilter(b, a, out, axis=0)
    for tb in np.arange(14.0, 30.5, 1.0):  # heartbeat under the problem scenes
        for off, g in ((0.0, 1.0), (0.26, 0.55)):
            sl = (t >= tb + off) & (t < tb + off + 0.6)
            tt = t[sl] - tb - off
            out[sl] += (0.22 * g * np.exp(-tt * 9) * np.sin(2 * np.pi * 50 * tt))[:, None]
    bh, ah = butter(2, 2500 / (sr / 2), "high")
    for r0, r1 in risers:  # noise risers into the reveals
        sl = (t >= r0) & (t < r1)
        noise = rng.normal(0, 1, (sl.sum(), 2))
        out[sl] += 0.09 * lfilter(bh, ah, noise, axis=0) * (((t[sl] - r0) / (r1 - r0)) ** 2)[:, None]
    bl, al = butter(2, 900 / (sr / 2))
    for th, g in [(x, 1.0) for x in hits] + [(x, 0.45) for x in soft_hits]:
        sl = (t >= th) & (t < th + 3.0)
        tt = t[sl] - th
        f = 38 + 34 * np.exp(-tt * 3)
        boom = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-tt * 1.6)
        burst = lfilter(bl, al, rng.normal(0, 1, sl.sum())) * np.exp(-tt * 14)
        out[sl] += (g * (0.5 * boom + 0.25 * burst))[:, None]
    ir_t = np.arange(int(2.8 * sr)) / sr
    wet = np.stack([fftconvolve(out[:, ch], rng.normal(0, 1, len(ir_t)) * np.exp(-ir_t / 0.8), mode="full")[:len(t)]
                    for ch in range(2)], 1)
    out = out + 0.22 * wet / (np.abs(wet).max() + 1e-9) * np.abs(out).max()
    fade = np.clip((dur - t) / 3.0, 0, 1) * np.clip(t / 1.5, 0, 1)
    out *= fade[:, None]
    out *= 0.89 / np.abs(out).max()
    wavfile.write(path, sr, (out * 32767).astype(np.int16))


# ----------------------------------------------------------------------------- main
def main(mode, stats_path=STATS):
    OUT.mkdir(parents=True, exist_ok=True)
    c = Ctx(stats_path)
    segs = timeline(c)
    dur = segs[-1][0] + segs[-1][1]
    at = {fn.__name__: t0 for (t0, d, fn, *_) in segs}
    print(f"duration {dur:.0f} s; scenes: " + ", ".join(f"{k} {v:.0f}" for k, v in at.items()))
    print("fine print:\n  " + "\n  ".join(fine_print(c.res)))
    print(f"Hopper probe {c.hop['i']}: imagined {c.hop['ret_raw'][-1]:.2f}, layer {c.hop['ret_dep'][-1]:.2f}, real "
          f"{c.hop['ret_real'][-1]:.2f}, median removed {c.hop['removed']:.3f} ({c.hop['n_ref']} probes)")
    print(f"HalfCheetah probe {c.hc['i']}: imagined {c.hc['ret_raw'][-1]:.2f}, layer {c.hc['ret_dep'][-1]:.2f}, real "
          f"{c.hc['ret_real'][-1]:.2f}, real dx {c.hc['real_dx']:+.3f}, median removed {c.hc['removed']:.3f}")
    print("result cards:", c.res, "mu", c.mu)
    assert c.hc["real_dx"] < 0  # "in reality the robot slides back"
    if mode == "preview":
        pv = OUT / "preview"
        pv.mkdir(exist_ok=True)
        for f in pv.glob("*.png"):
            f.unlink()
        for (t0, d, fn, *_ ) in segs:
            fracs = (0.12, 0.4, 0.62, 0.85) if fn in (scene_twist, scene_result, scene_stress, scene_control) \
                else (0.5, 0.85)
            for frac in fracs:
                gt = t0 + frac * d
                compose(c, segs, gt, int(gt * FPS)).save(pv / f"{gt:05.1f}_{fn.__name__}.png")
        print("wrote previews to", pv)
        return
    wav = OUT / "concept_soundtrack.wav"
    tw = at["scene_twist"]
    soundtrack(wav, dur, hits=[14.0, tw + 15.4, at["scene_title"]],
               soft_hits=[31.0, 44.0, tw, at["scene_result"], at["scene_stress"], at["scene_usecase"]]
               + [at["scene_control"]],
               risers=[(tw - 4.0, tw), (tw + 12.4, tw + 15.4)])
    exe = shutil.which("ffmpeg")
    assert exe, "ffmpeg not found on PATH"
    # v2: video-only chunks of 15 s, each kept once finished (written to .tmp, then renamed), so a failure costs
    # one chunk ("resume" keeps finished chunks; "full" starts over); then one concat with the soundtrack
    parts = OUT / "parts"
    parts.mkdir(exist_ok=True)
    if mode == "full":
        for f in parts.glob("*"):
            f.unlink()
    n, chunk = int(dur * FPS), 15 * FPS
    names = []
    for i, k0 in enumerate(range(0, n, chunk)):
        part = parts / f"part_{i:02d}.mp4"
        names.append(part.name)
        if part.exists():
            continue
        wait_for_memory(MEM_START_GB, f"chunk {i}")
        tmp = parts / f"part_{i:02d}.tmp.mp4"
        proc = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                 f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
                                 "-crf", "18", "-threads", "2", "-x264-params", "rc-lookahead=20",
                                 "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)
        for k in range(k0, min(n, k0 + chunk)):
            if k % 30 == 0 and commit_free_gb() < MEM_PAUSE_GB:  # give the memory back; resume restarts here
                proc.kill()
                proc.wait()
                tmp.unlink(missing_ok=True)
                print(f"frame {k}: free commit {commit_free_gb():.1f} GB < {MEM_PAUSE_GB} GB, stopping (exit 75); "
                      f"chunks before {i} are kept", flush=True)
                sys.exit(75)
            proc.stdin.write(np.asarray(compose(c, segs, k / FPS, k), np.uint8).tobytes())
        proc.stdin.close()
        assert proc.wait() == 0, "ffmpeg failed"
        tmp.rename(part)
        print(f"chunk {i} done (frames {k0}-{min(n, k0 + chunk) - 1}), free commit {commit_free_gb():.1f} GB",
              flush=True)
    for s in _stage.values():
        s.close()
    (parts / "list.txt").write_text("".join(f"file '{p}'\n" for p in names))
    mp4 = OUT / "concept.mp4"
    subprocess.run([exe, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(parts / "list.txt"),
                    "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-shortest", "-movflags", "+faststart", str(mp4)], check=True)
    print(f"wrote {mp4} ({n} frames, {mp4.stat().st_size / 1e6:.1f} MB)")


MEM_START_GB, MEM_PAUSE_GB = 3.0, 1.2  # free commit (RAM + page file) to start a chunk / below which it stops


def commit_free_gb():
    """Free commit charge in GB (Windows: what is left before allocations fail); inf elsewhere."""
    if sys.platform != "win32":
        return float("inf")
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                   [(f, ctypes.c_ulonglong) for f in ("tp", "ap", "tpf", "apf", "tv", "av", "aev")]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.apf / 2 ** 30


def wait_for_memory(need_gb, where):
    """Pause (never fail) while the machine is short of memory, so the render cannot starve the training run."""
    import time
    told = False
    while commit_free_gb() < need_gb:
        if not told:
            print(f"{where}: waiting, free commit {commit_free_gb():.1f} GB < {need_gb} GB", flush=True)
            told = True
        time.sleep(30)
    if told:
        print(f"{where}: resumed, free commit {commit_free_gb():.1f} GB", flush=True)


if __name__ == "__main__":
    md = sys.argv[1] if len(sys.argv) > 1 else "preview"
    if md in ("full", "resume"):
        wait_for_memory(MEM_START_GB, "start")
    main(md, sys.argv[2] if len(sys.argv) > 2 else STATS)
