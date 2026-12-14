"""Stage 13 baseline: official TD-MPC2 (tools/ext/tdmpc2, commit 332f19e, unchanged) on this paper's tasks.

Declared in RESEARCH_NOTES.md (stage 13 and its amendment) before any run. This launcher only
  * registers paper-hopper / paper-halfcheetah / paper-ant (Gymnasium v5 robots, the same versions as the
    experiment environment),
  * replaces the environment reward with the reward every other method in the paper plans with,
  * records the per-step reward of every training step (the step-0 evaluation episode is excluded),
then calls TD-MPC2's own train() with the declared overrides. Writes results/stage13/{env}_tdmpc2_seed{seed}.json.
Runs in tools/venv_tdmpc2 (its own environment). GPU: queue only.
Usage: tools/venv_tdmpc2/Scripts/python.exe baselines/tdmpc2_run.py --env Hopper-v5 --seed 10
"""
import argparse
import json
import os
import pathlib
import runpy
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT / "tools" / "ext" / "tdmpc2" / "tdmpc2"
TASK = {"Hopper-v5": "paper-hopper", "HalfCheetah-v5": "paper-halfcheetah", "Ant-v5": "paper-ant"}
REC = {"on": True, "r": [], "done": []}


def paper_reward(env_name, data, act):
    vx = float(data.qvel[0])
    a2 = float(np.sum(np.square(act)))
    if env_name.startswith("Hopper"):
        return vx + 1.0 - 1e-3 * a2
    if env_name.startswith("Ant"):  # Gymnasium Ant-v5 without its contact cost, as everywhere in the paper
        return vx + 1.0 - 0.5 * a2
    return vx - 0.1 * a2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=sorted(TASK), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--smoke", action="store_true", help="600 steps (500 random) to test the setup; no result file")
    a = p.parse_args()
    steps, seed_steps = (599, 499) if a.smoke else (12399, 9999)

    sys.path.insert(0, str(REPO))
    os.environ.setdefault("MUJOCO_GL", "glfw")
    import envs.mujoco as em  # TD-MPC2's classic-MuJoCo wrapper
    import trainer.online_trainer as ot
    import gymnasium
    import envs as tenvs
    from envs.wrappers.tensor import TensorWrapper

    # Gymnasium 1.x compatibility (the pinned TD-MPC2 code was written for an older Gymnasium). Logging and
    # attribute access only; nothing that affects learning.
    if not hasattr(gymnasium.logger, "set_level"):  # removed in Gymnasium 1.0; min_level replaces it
        gymnasium.logger.set_level = lambda level: setattr(gymnasium.logger, "min_level", level)
    if not hasattr(TensorWrapper, "max_episode_steps"):  # Gymnasium 1.0 dropped Wrapper.__getattr__ forwarding
        TensorWrapper.max_episode_steps = property(lambda self: self.env.max_episode_steps)

    # TD-MPC2's make_env sets cfg.seed_steps = max(1000, 5 * episode length), 5000 here, which would override the
    # declared seeding phase (seed_steps below). Restore the declared value and record what the run used.
    make_env0 = tenvs.make_env

    def make_env(cfg):
        declared = cfg.seed_steps
        env = make_env0(cfg)
        cfg.seed_steps = declared
        REC["seed_steps"], REC["episode_length"] = int(cfg.seed_steps), int(cfg.episode_length)
        return env

    tenvs.make_env = make_env  # train.py does "from envs import make_env" when it runs, so it gets this one

    em.MUJOCO_TASKS[TASK[a.env]] = a.env
    step0 = em.MuJoCoWrapper.step

    def step(self, action):
        obs, _, done, info = step0(self, action)
        r = paper_reward(a.env, self.env.unwrapped.data, action)
        if REC["on"]:
            REC["r"].append(r)
            REC["done"].append(bool(done))
        return obs, r, done, info

    em.MuJoCoWrapper.step = step
    eval0 = ot.OnlineTrainer.eval

    def eval_(self):  # the step-0 evaluation is not part of the 12,400 training steps
        REC["on"] = False
        try:
            return eval0(self)
        finally:
            REC["on"] = True

    ot.OnlineTrainer.eval = eval_

    run_dir = ROOT / "results" / "stage13" / "runs" / f"{a.env}_seed{a.seed}{'_smoke' if a.smoke else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)  # TD-MPC2 and hydra write their logs under the working directory
    train_py = str(REPO / "train.py")
    sys.argv = [train_py, f"task={TASK[a.env]}", f"seed={a.seed}", f"steps={steps}", f"seed_steps={seed_steps}",
                "model_size=5", "episodic=true", "compile=false", "enable_wandb=false", "save_video=false",
                "eval_freq=1000000000", "eval_episodes=1", "exp_name=paper", "hydra.run.dir=.",
                "hydra/launcher=basic"]  # config.yaml defaults to a cluster launcher (submitit), not needed here
    t0 = time.time()
    # Run train.py as the main script: hydra finds config.yaml next to it. The patched modules above are
    # already imported, so train.py's own imports pick up the patches.
    runpy.run_path(train_py, run_name="__main__")

    r = np.array(REC["r"])
    assert REC.get("seed_steps") == seed_steps, (REC.get("seed_steps"), seed_steps)
    if a.smoke:
        print(f"SMOKE OK: {len(r)} recorded steps, seed_steps used {REC['seed_steps']}, episode length "
              f"{REC['episode_length']}, mean reward of the last 100 {r[-100:].mean():.3f}, "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        return
    out = {"env": a.env, "method": "tdmpc2", "seed": a.seed, "commit": "332f19e", "n_steps": int(len(r)),
           "seed_steps": REC["seed_steps"], "episode_length": REC["episode_length"],
           "reward_per_step_last800": float(r[-800:].mean()), "reward_per_step_agent_steps": float(r[10000:].mean()),
           "episode_ends_last800": int(np.sum(REC["done"][-800:])), "minutes": round((time.time() - t0) / 60, 1),
           "rewards": r.round(5).tolist(), "done": REC["done"]}
    assert len(r) == 12400, len(r)
    dest = ROOT / "results" / "stage13"
    (dest / f"{a.env}_tdmpc2_seed{a.seed}.json").write_text(json.dumps(out))
    print(json.dumps({k: v for k, v in out.items() if k not in ("rewards", "done")}), flush=True)


if __name__ == "__main__":
    main()
