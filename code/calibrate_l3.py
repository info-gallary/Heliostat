"""Chooses the L3 layer configuration for a robot from real transitions only
(stage 5c rule in RESEARCH_NOTES.md): the cheapest setting whose real median
residual is at most 2% of the v' = v median.

Residual of a real transition: ||v'_true - P_L3(v'_true)||_M / sqrt(m), the
distance of the truth from the admissible set in the kinetic metric. The
v' = v baseline is ||v'_true - v||_M / sqrt(m), the scale of one step's
velocity change.
"""
import argparse
import itertools
import json
import pathlib
import time

import numpy as np
import torch

from exploit_test2 import Task, collect_random
from robot_torch import DEV, ContactLayer, Graphed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--n", type=int, default=20000)
    p.add_argument("--ks", type=int, nargs="+", default=[4, 6, 8])
    p.add_argument("--slots", default="0;0,2")
    p.add_argument("--bar", type=float, default=0.02)
    p.add_argument("--rk4", action="store_true", help="free motion by MuJoCo's RK4 (robot_torch.PlanarRobot)")
    p.add_argument("--limit-end", action="store_true", help="joint limits also active if reached by the end of the step")
    p.add_argument("--fista", type=int, default=50, help="FISTA iterations of the NNLS solver")
    p.add_argument("--limit-margin", type=float, default=0.05, help="joint-limit activation margin, rad")
    p.add_argument("--slot-config", default="off", choices=["off", "free", "end"],
                   help="impulse columns at the start (off), at each slot's free-motion configuration, or at q' (end)")
    p.add_argument("--normalise", action="store_true", help="column-normalised FISTA")
    p.add_argument("--contact-margin", type=float, default=0.03, help="contact activation margin, m")
    p.add_argument("--tag", default="", help="suffix of the output file name")
    a = p.parse_args()
    task = Task(a.env)
    rng = np.random.default_rng(0)
    task.env.reset(seed=0)
    obs, act, nxt = map(np.array, zip(*collect_random(task, a.n, rng)))
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=DEV)
    obs, act, nxt = t(obs), t(act), t(nxt)
    k = task.nq_obs
    spatial = task.u.model.jnt_type[0] == 0  # floating-base 3D robot: positions are not projected
    slot_sets = [tuple(int(s) for s in grp.split(",")) for grp in a.slots.split(";")]
    slot_config = {"off": False, "free": True, "end": "end"}[a.slot_config]
    rows = []
    for K, slots in itertools.product(a.ks, slot_sets):
        # project_q only changes the returned positions; velocities and residuals are as for l3.
        layer = ContactLayer(task.env, fista_iters=a.fista, limit_margin=a.limit_margin, k_contacts=K, slots=slots, project_q=not spatial,
                             rk4=a.rk4 and not spatial, limit_end=a.limit_end,
                             slot_config=slot_config, margin=a.contact_margin, normalise=a.normalise)
        if K > len(layer.robot.cand_mu):
            continue
        resid, base, qres, qbase = [], [], [], []
        with torch.no_grad():
            for i in range(0, a.n, 400):
                o, u, n1 = obs[i:i + 400], act[i:i + 400], nxt[i:i + 400]
                out, r = layer(o, u, n1, return_resid=True)
                qres.append(torch.full_like(r, float("nan")) if spatial else (out[:, :k] - n1[:, :k]).norm(dim=-1))
                qbase.append((n1[:, :k] - o[:, :k]).norm(dim=-1))
                M, _, _ = layer.robot.dynamics(layer.full_q(o[:, :k]), o[:, k:])
                L = torch.linalg.cholesky(M)
                dv = (n1[:, k:] - o[:, k:])[..., None]
                base.append((L.transpose(1, 2) @ dv).squeeze(-1).norm(dim=-1) / np.sqrt(layer.mass_total))
                resid.append(r)
        resid, base = torch.cat(resid).cpu().numpy(), torch.cat(base).cpu().numpy()
        qres, qbase = torch.cat(qres).cpu().numpy(), torch.cat(qbase).cpu().numpy()
        g = Graphed(layer)
        x = (obs[:400], act[:400], nxt[:400])
        for _ in range(3):
            g(*x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            g(*x)
        torch.cuda.synchronize()
        cols = layer.E_ones.shape[1] * len(slots)  # impulse coefficients per call
        rows.append({"K": layer.k, "slots": list(slots), "rk4": a.rk4, "limit_end": a.limit_end,
                     "fista_iters": a.fista, "limit_margin": a.limit_margin, "slot_config": slot_config, "normalise": a.normalise, "margin": a.contact_margin, "columns": cols,
                     "resid_median": float(np.median(resid)), "resid_p90": float(np.percentile(resid, 90)),
                     "resid_p99": float(np.percentile(resid, 99)), "base_median": float(np.median(base)),
                     "ms_per_call": round((time.time() - t0) / 20 * 1000, 1)})
        rows[-1]["ratio"] = rows[-1]["resid_median"] / rows[-1]["base_median"]
        # Stage 6 check: positions from physics vs real q' (median), relative to the median |q' - q|.
        rows[-1]["q_resid_median"] = float(np.median(qres))
        rows[-1]["q_base_median"] = float(np.median(qbase))
        rows[-1]["q_ratio"] = rows[-1]["q_resid_median"] / rows[-1]["q_base_median"]
        print(rows[-1], flush=True)
    ok = sorted([r for r in rows if r["ratio"] <= a.bar], key=lambda r: (r["columns"], len(r["slots"])))
    out = {"env": a.env, "n": a.n, "rule": f"cheapest with median residual <= {a.bar:.0%} of v'=v median",
           "grid": rows, "chosen": ok[0] if ok else None}
    pathlib.Path(f"results/l3_calibration_{a.env}{a.tag}.json").write_text(json.dumps(out, indent=1))
    print("chosen:", out["chosen"])


if __name__ == "__main__":
    main()
