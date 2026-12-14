"""Stage 11 ablations of the L3 layer inside MPC (review response, 2026-11-08; descriptive, declared in
RESEARCH_NOTES.md before any run). The stage 5b protocol and code (mbrl_compare.run) are used
unchanged; only the layer's configuration is overridden:

  k2     K = 2 contact candidates instead of 4 (Hopper)
  f10    10 FISTA iterations instead of 50 (solver accuracy)
  mu0    friction coefficient 0 in the layer: frictionless, normal impulses only
  mu5    friction coefficient 5 in the layer: a near half-space, unilateral only

The simulator is never changed; mu0/mu5 change only what the layer assumes about the world.
Writes results/stage4/{env}_l3_{variant}_seed{seed}.json. GPU: queue only.
Usage: python ablate_l3.py --env Hopper-v5 --variant k2 --seed 10
"""
import argparse

import torch

import mbrl_compare as mc

VARIANTS = {"k2": dict(k_contacts=2), "f10": dict(fista_iters=10), "mu0": dict(), "mu5": dict()}
MU = {"mu0": 0.0, "mu5": 5.0}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Hopper-v5")
    p.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    base = mc.l3_config
    mc.l3_config = lambda env_name: {**base(env_name), **VARIANTS[a.variant]}
    if a.variant in MU:
        real_layer = mc.ContactLayer

        def layer_with_mu(*args, **kwargs):
            layer = real_layer(*args, **kwargs)
            layer.mu = torch.full_like(layer.mu, MU[a.variant])  # before the CUDA graph is captured
            return layer
        mc.ContactLayer = layer_with_mu
    mc.run(a.env, f"l3_{a.variant}", a.seed, iters=6, steps=400, horizon=15, warmup=10000)


if __name__ == "__main__":
    main()
