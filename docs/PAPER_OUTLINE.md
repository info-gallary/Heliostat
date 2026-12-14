# Paper outline (working draft)

Title (changed 9 Dec 2026, see paper/main.tex): **Heliostat: Corrector, Critic, or Just a Second Opinion? Pre-Registered Tests of Action-Coupled Physics in Model-Based Planning**

**Status 8 Dec 2026, stale below this line:** the stage 19 control found that a second learned model in the physics
layer's place earns as much reward on all three robots. The paper may no longer credit that reward gain to physics.
The pitch and contributions below predate this and several earlier stages; paper/main.tex is the current statement.

Target: ICML 2027 (deadline expected late January 2027; unconfirmed). Backup: NeurIPS 2027.
Two authors; names and order are in paper/main.tex (contributions not yet written). Every number below comes from a pre-registered test in RESEARCH_NOTES.md.

## One-paragraph pitch

Model-based RL planners find and exploit errors in learned world models. The
standard physics-informed answer is to make the world model respect conservation
laws (energy, momentum: HNN, LNN, port-Hamiltonian and dissipative layers). We
test this answer with pre-registered experiments and find that it fails for a
specific reason: conservation laws constrain (s, s') but not the action, so a
model can still claim that *this* action produces an outcome that only some
other action could. A constraint that couples the action works: given the
commanded torques, a robot's URDF fixes its motion up to contact impulses, and
projecting predictions onto that set (Gauss's principle of least constraint
with the network's prediction as the target) removes 70-94% of the exploited
return, against 1-30% for the conservation laws. [Stage 5b: effect on real
performance inside MPC, pending.]

## Contributions

1. A pre-registered, negative diagnosis. Two standard conservation priors do
   not stop exploitation:
   - energy passivity: falsified (stage 2);
   - centroidal momentum with friction cone (the "Newton layer"): learned models
     violate it by up to 66,000x and the violation tracks overestimation
     (rho = 0.59), but as a planning-time layer it gives no gain and *raises*
     overestimation in 5/5 seeds on HalfCheetah (stage 4).
2. The mechanism. A projection inside the planner is an optimisation target.
   The same constraint is a good critic (it lowers the imagined return of plans
   made without it in 5/5 seeds) but an exploitable corrector (stage 4b). Most
   exploited return is physically possible for *some* action (stage 5a: the
   cone removes 30% on HalfCheetah and 1% on Hopper).
3. Principle and architecture: known robot, unknown world.
   v' = v_free(q, v, a) + R(q) lambda, with lambda restricted to unilateral
   friction-cone contact impulses and one-sided joint-limit impulses. A
   least-constraint projection layer, batched and differentiable, built in
   closed form from the robot model file (matches MuJoCo to 1e-7), runs as a
   CUDA graph at about 12-48 ms per 400 predictions on a laptop GPU.
4. Theory:
   - friction speed limit |v_x(t) - v_x(0)| <= mu (v_z(t) - v_z(0) + g t);
   - floating-base lemma: the least-constraint momentum correction is a pure
     base translation, since m M^-1 J^T = base block, J M^-1 J^T = I/m;
   - the Newton layer as the special case of the L3 layer that keeps only the
     base rows.
5. Evidence: [stage 5b, pending] reward and overestimation in MPC against a
   single model and a 5-model PETS ensemble, with the same tests the Newton
   layer failed.

## Sections

1. Introduction: exploitation, physics priors, our question, and the answer in
   one figure (share of exploited return removed: energy / centroidal /
   action-coupled).
2. Protocol: pre-registration, kill criteria, seeds, paired bootstrap. Honest
   reporting is part of the contribution.
3. A hierarchy of physics knowledge:
   - L1 conservation: energy, centroidal cone; the friction speed-limit
     theorem; the floating-base lemma.
   - L3 action-coupled: least constraint with contact cones; why the action
     matters.
4. Architecture: the least-constraint layer.
   - Closed-form planar rigid-body model.
   - In-step impulse response.
   - FISTA for the NNLS.
   - CUDA graph.
   - Cost.
5. Experiments:
   - 5.1 Do models break physics? (stage 3)
   - 5.2 Conservation layers in MPC (stage 4) and why they backfire (stage 4b)
   - 5.3 How much exploited return each level of physics removes (stage 5a)
   - 5.4 The L3 layer in MPC (stage 5b)
   - 5.5 Compute
6. Related work:
   - Physics models against exploitation: Lutter et al. 2021, a fixed-base arm
     with no contact.
   - Gauss-principle learning: Geist & Trimpe 2020, Gaussian processes, no
     planning.
   - Contact-aware learned models: Zhong et al. 2021; Grandia et al. 2018.
   - Constraint layers: Kolter & Manek 2019; dissipative layers 2024-26;
     PH-Dreamer.
   - Uncertainty and pessimism in MBRL: PETS, MBPO, MOPO, MOReL.
7. Limitations:
   - Planar robots.
   - The robot model is assumed known (it is not learned).
   - Simulation only.
   - Capsule contact candidates.
   - The HalfCheetah 0.05 s step needs in-step impulse slots.
   - Positions are not projected.

Full draft: `paper/main.tex` with `paper/refs.bib`. Stage 5b numbers are
marked `\todo`. Figures are made by `python make_figures.py`.

## What a top-venue reviewer will ask, and the answer we are building

ICML 2027 deadline: estimated 22 January 2027, with abstracts due 16 January.
This is not official yet; check icml.cc.

| # | Likely objection | Status / experiment |
|---|---|---|
| 1 | "Known dynamics plus learned contact already exists" (Levy et al. CoRL 2024; Huang et al. ICLR 2026) | Stage 7 on Hopper done: ss = 2.14 (no better than single 2.10); l3 - ss = +0.33 (5/5); ss_l3 - ss = +0.39 (5/5); ss_l3 = 2.53 is the best Hopper method. The cone is the active ingredient and it stacks on the prior work's structure. HalfCheetah ss/ss_l3 queued after Ant. |
| 2 | "Overestimation goes *up* with your layer on Hopper" | Stage 6 (l3q) failed its real-data gate on both robots (8.3%, 2.7% vs 2%) and was not run. Post hoc (reported as an observation): the rise disappears on the ss base (ss_l3 4.9 vs l3 7.1, CI [0.7, 3.6], 4/5) at the same reward. Candidate, not pre-registered: a no-launch bound on the normal impulse. |
| 3 | "Only one robot works" | Stage 5b: the layer helps on both robots (Hopper significant, HalfCheetah 4/5 not significant). Walker2d is out of scope, final: 4.9% -> 2.4% after three layer corrections, above the 2% bar; reported as a limitation of the frozen-M impulse model. |
| 4 | "Planar toys; no 3D robot" | Stage 8: the exact 3D model passed gate 1 (1e-7). Gate 2 first grid 6.6%; one pre-registered probe round (per-substep columns, wider contact margin) running; if it fails, Ant is out and the paper has two robots plus a validated 3D model with a reported gap. |
| 5 | "Tiny data budget, low absolute returns" | Frame as the sample-efficiency regime (12.4k steps). Add one longer run (15 iterations) on the best robot. |
| 6 | "The robot model is never exactly known" | Robustness runs: mass ±20%; friction unknown with an upper bound mu_max (the larger cone still contains the truth). |
| 7 | "Which parts matter?" | Ablations: K, slots, FISTA iterations, no-launch bound. Stage 7 (cone vs structure) is the main one. |
| 8 | "Only CEM-MPC" | Optional: an MBPO/SAC learner with the layer in model rollouts, if compute allows. |

Stage 5b outcome (2026-11-07): Q1 holds (Hopper +0.36 significant, 5/5;
HalfCheetah +0.14, 4/5, not significant, no loss). Q2 holds on HalfCheetah
(4/5), fails on Hopper (1/5). Q3 holds on Hopper (beats 5-model PETS), fails
on HalfCheetah (0.28 vs 0.51). Kill not met. Stage 6 killed by its gate.
Walker2d out of scope, final (2.06% after the L3-end variant). Ant in scope
via the L3-end variant (1.22%); its runs started 2026-11-07 20:21.
Stage 7 on Hopper (2026-11-07): l3 beats ss (+0.33, 5/5) and ss_l3 beats ss
(+0.39, 5/5); ss_l3 = 2.53 with no overestimation rise. The method-paper
branch of the gate below is alive pending Ant Q1-Q3 and HalfCheetah S1-S3.

Decision gate, after 5b, 6 and 7:
- Method paper: l3 helps on at least 2 of 3 robots and beats ss. Go for ICML
  with the 3D robot added.
- Analysis paper: it helps only on Hopper. Go to ICML or NeurIPS with the
  framing "which physics stops exploitation" and the pre-registered negative
  results as the core. Robotics venues (CoRL, RSS) are the fallback.
- Hardware: one RTX 3050, and only one run at a time while other workloads
  share the PC. This is about 20 Hopper-size runs per day.

Review response (2026-11-08, stage 11 in RESEARCH_NOTES). An ICML-style review scored the draft 3/6
(weak reject), with 4/6 reachable. Accepted fixes:
- Layout: the paper now uses ICML 2026 geometry (6.75 x 9 in, 3.25 in columns, Times 10 pt). The main
  body ends on page 8 with room for the pending results; appendices follow the references.
- Theory: Proposition 1 now has a residual form (slack = measured real residual). C_L3 is called an
  outer approximation, and a new proposition bounds the L3 reward width only under an impulse budget,
  which is not implemented.
- Attribution: stage 5a is labelled an oracle diagnostic. Unfiltered shares are reported (L3 0.89 /
  0.54 of total overestimation). The deployed-layer rerun (physics5d.py, 10 jobs) is queued.
- Statistics: exact sign and Wilcoxon tests next to the bootstrap (Appendix A). Seeds 15-19 are queued
  for single, l3, ss, ss_l3 and pets on both planar robots.
- Ablations (ablate_l3.py, Hopper seeds 10-12): layer friction 0 and 5, FISTA 10, K = 2.
- Framing: "constraints that ignore the action, or involve it only through a scalar budget, versus full
  rigid-body action coupling".
Still open from the review: Ant results, HalfCheetah ss, a contemporary baseline (TD-MPC2), and the
anonymised release of the pre-registration log.

Update 2026-11-09: Ant and HalfCheetah ss are done and reported (Ant: Q1 barely, Q2 and Q3 fail; HalfCheetah: ss
gives the gain, the layer lowers overestimation only). Stage 10 closed negative (K1 0.46 vs 0.8). Still open:
ten-seed statistics, ablations, P5, TD-MPC2 baseline (compute decision), bounded-impulse layer, anonymised log.
