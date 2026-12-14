# Do model-based RL agents exploit energy that their world model creates?

Working notes. Started 2026-11-06.

## Question

Planners that optimise through a learned dynamics model find and exploit its
errors ("model exploitation"). The standard defence is an ensemble of models
and a penalty on their disagreement. We ask whether a large share of this
exploitation runs through one physically checkable channel: the model creates
mechanical energy that the actuators could not have supplied.

## Physics

For a mechanical system with energy E(q, v) = T(q, v) + V(q), actuator forces
tau = G a, and any mix of friction, damping and inelastic contact,

    E(s_{t+1}) - E(s_t) <= W_t,    W_t = integral of tau . v over the step     (1)

Dissipation can only remove energy, so (1) holds without knowing friction or
contact parameters. It needs only the energy function (masses, inertias,
gravity, springs) and the actuator map G. For a learned model's predicted
transition we compute

    r_t = E(s_hat_{t+1}) - E(s_hat_t) - W_hat_t

where W_hat_t uses the trapezoid rule on the predicted end-point velocities.
r_t > 0 means energy was created. A stricter "balance" variant also subtracts
known joint damping, r_b = r_t + D_hat_t.

## Stage 1 result: does (1) hold on real transitions?

20,000 real transitions per environment under random correlated actions
(`energy_check.py`, `results/stage1_energy_check.json`).

| Environment | Violations with exact work | Violations with endpoint work estimate | 99.9th pct of r_t (estimate) | Median abs dE |
|---|---|---|---|---|
| HalfCheetah-v5 | 0.0% | 4.2% | 8.2 | 12.2 |
| Hopper-v5 | 6.3% | 11.1% | 3.1 | 4.8 |
| Walker2d-v5 | 29.5% | 42.6% | 238.8 | 8.7 |

On HalfCheetah, (1) holds exactly in simulation. Hopper and Walker2d clip
velocities to +-10 in their observations, so energy computed from observations
is wrong once the body moves fast. We set them aside until the true state can
be used. The endpoint work estimate adds noise (RMSE 7.3 on HalfCheetah), so
every check uses a tolerance tau set at the 99.9th percentile of r_t on real
transitions, which flags 0.1% of real physics by construction.

## Stage 2 hypotheses, fixed before seeing results

Setup (`exploit_test.py`): HalfCheetah-v5, 5-member deterministic MLP ensemble,
20k random transitions plus 3 rounds of 300-step CEM-MPC data. CEM plans
through member 0 only (horizon 15). At 150 real start states per seed (seeds 0,
1, 2) we compare the CEM plan with a random correlated action sequence. We roll
each out in the model and replay it in the real simulator from the same state.

Disclosure: a first run crashed while saving. Its only visible output was the
MPC returns (-70, 81, 181) and a warning that one thresholded metric was
constant across rollouts. No other result was seen before these criteria were
written.

H1 (exploitation). Planned sequences make the model create more energy than
random sequences from the same start states.
Test: paired one-sided Wilcoxon signed-rank on the per-rollout sum of r_t
(plan minus random). Supported if pooled p < 0.01 and the median difference is
positive in all 3 seeds.

H1b (control for speed). In the model, planned rollouts create more energy than
the real replay of the same actions. Real replays share the actions and speeds,
so this separates model error from "fast motion has larger residuals".
Test: paired one-sided Wilcoxon on model r_t sum minus real r_t sum. Same bar.

H2 (signal). Across planned rollouts, return overestimation (predicted minus
real return) rises with model-created energy.
Supported if the pooled Spearman rho >= 0.3 and its 95% bootstrap CI excludes 0.

H3 (exploratory, not confirmatory). Compare rho for created energy with rho for
ensemble disagreement, with a bootstrap CI on the difference.

Kill criterion. If H1b and H2 both fail, energy creation is not the main
channel of exploitation on HalfCheetah at this horizon. Next steps would then
be (a) the stricter balance variant, (b) longer horizons, (c) Hopper and
Walker2d with true states. If those fail too, drop the idea.

Known limits. One environment so far, one planner (CEM), short horizon,
deterministic models, endpoint work estimate. Condition (1) is necessary, not
sufficient: a model can be wrong in physically plausible ways that this check
cannot see.

## Stage 2 result: the energy hypothesis fails (kill criterion met)

`results/stage2_analysis.json`, 3 seeds x 150 start states.

- Planning inflates predicted return: mean overestimate 13.6 for planned
  sequences against 1.2 for random ones.
- H1 holds (pooled p = 8e-14): planned sequences show more energy residual than
  random ones.
- H1b fails (pooled p = 0.54; one seed goes the other way): the real replay of
  the same actions shows about as much residual. The extra residual comes from
  fast, high-power motion and endpoint work error, not from the model creating
  energy.
- H2 fails: overestimation correlates negatively with energy residual
  (rho = -0.35, CI [-0.43, -0.27]). The balance variant gives rho = 0.00.
- Ensemble disagreement tracks overestimation far better (rho = +0.53).

Conclusion: on HalfCheetah the planner does not cheat by creating energy. The
reward is forward speed, and a model can fake speed while conserving energy,
for example by moving kinetic energy from the joints into the torso.

## Stage 3: momentum hypothesis (post hoc, so tested on fresh seeds 3-5)

Physics. Motors, joint damping and joint limits are internal forces, so they
cannot change centre-of-mass momentum. Only gravity and ground contact can. On
flat ground the net contact force over a step must lie in the friction cone:

    F = m (v_com' - v_com) / dt + m g z_hat,   F_z >= 0,   |F_x| <= mu F_z     (2)

The violation is measured as the distance of F from the cone times dt, which is
COM velocity gained without ground support, in m/s per step.

Stage 3a, real transitions (`momentum_check.py`): (2) holds to numerical
precision on Hopper (99.9th percentile 2e-5 m/s) and Walker2d (5e-4 m/s). It is
looser on HalfCheetah (99.9th percentile 0.09 m/s), likely because of soft
contacts, so the check uses a tolerance calibrated on real data.

Stage 3b hypotheses, fixed before running (`exploit_test2.py`). Same protocol as
stage 2, on HalfCheetah and Hopper. Hopper uses its true, unclipped state.
Seeds 3, 4 and 5 are new.

M1b. For planned sequences, the model breaks (2) more than the real replay of
the same actions does. Paired one-sided Wilcoxon on summed violation (model
minus real). Supported per environment if pooled p < 0.01 and the median
difference is positive in every seed.

M2. Return overestimation rises with model violation of (2): pooled Spearman
rho >= 0.3 with a 95% bootstrap CI excluding 0, per environment.

M3 (exploratory). Partial rho of overestimation and violation, controlling for
ensemble disagreement, to see whether the physics signal adds information.

Kill criterion. If M1b and M2 both fail in both environments, drop the
"physics-violation exploitation" framing.

### Stage 3b result: kill criterion not met

`results/stage3_analysis.json`, seeds 3-5, 150 start states each.

| | Hopper | HalfCheetah |
|---|---|---|
| Unsupported COM velocity, model rollout (planned) | 0.086 m/s | 1.36 m/s |
| Same actions, real replay | 1.3e-6 m/s | 0.11 m/s |
| M1b (model breaks Newton more than reality) | holds, p = 2e-69, all seeds | holds, p = 1e-74, all seeds |
| M2 rho(overestimate, violation) | 0.08 [-0.01, 0.18], fails | 0.59 [0.53, 0.66], holds |
| rho(overestimate, ensemble disagreement) | 0.19 | 0.75 |
| M3 partial rho given disagreement | 0.10 | -0.05 |
| Mean overestimate, planned vs random | 2.1 vs -0.2 | 14.5 vs 0.4 |

Reading:
- Learned models break Newton's laws by orders of magnitude more than the
  simulator does, on both robots. On HalfCheetah the violation tracks the
  planner's overestimation (rho = 0.59), where energy did not (stage 2).
- As a detector, ensemble disagreement is stronger and the Newton signal adds
  nothing beyond it (partial rho about 0). The contribution therefore has to be
  correction, not detection: one model plus the layer, against five models
  that only measure their own spread.
- Hopper's planner barely overestimates (2.1), so there is little exploitation
  for any signal to track there.

## Stage 4 hypotheses, fixed before running (`mbrl_compare.py`)

Four methods (single, newton, pets, pets_newton), HalfCheetah and Hopper,
seeds 10-14, 6 iterations of 400 MPC steps after 10k random steps. Score: real
reward per step averaged over the last 2 iterations, paired by seed.

P1. newton beats single: the mean paired improvement is > 0 with a 95%
bootstrap CI over seeds excluding 0, in at least one environment, with no
significant loss in the other.
P2. newton reduces mean overestimation against single in at least 4 of 5 seeds,
per environment.
P3. newton (1 model) matches pets (5 models): the CI of (newton - pets) includes
0 or is above it. Wall-clock time is reported.
P4 (exploratory). pets_newton beats pets.

Kill or pivot. If P1 and P2 both fail in both environments, applying the layer
only at planning time does not help. Next would be training the model through
the layer, and if that also fails, reporting the negative result.

### Friction speed limit (theorem)

Planar robot, flat ground, friction coefficient mu, total mass m, gravity g.
Any trajectory consistent with Newton's laws and Coulomb unilateral contact
satisfies, for every t,

    |v_x(t) - v_x(0)| <= mu ( v_z(t) - v_z(0) + g t )                        (3)

Proof. m dv_x = integral F_x and m dv_z = integral F_z - m g t. By the cone,
|integral F_x| <= integral |F_x| <= mu integral F_z = mu m (dv_z + g t).

Consequence. With reward r_t = v_com,x(t) - c|a_t|^2, a model whose
predictions pass through the Newton layer cannot promise forward acceleration
above mu g on average (about 3.9 m/s^2 for HalfCheetah, 19.6 m/s^2 for Hopper),
up to the bounded v_z term. Its imagined H-step return is therefore bounded by

    sum_t r_t <= H v_x(0) + mu sum_t (v_z(t) - v_z(0) + g t dt)

An unconstrained model has no such bound. Gym rewards use root velocity, not
COM velocity; the two differ by internal motion, bounded by joint speeds.
That gap is a stated limitation.

### Lemma: the least-constraint momentum correction is a base translation

For a floating-base robot whose base has translational coordinates, the
minimal kinetic-energy correction that changes COM velocity by d,
dv = M^-1 J^T (J M^-1 J^T)^-1 d, equals d added to the base's linear velocity,
with every joint velocity unchanged.

Why: a uniform translation u of the whole robot has generalised velocity
e_base u. Its generalised momentum is M e_base u = m J^T u, because the kinetic
energy of a pure translation is m |u|^2 / 2 and J maps velocities to COM
velocity. Hence M^-1 J^T = e_base / m and J M^-1 J^T = J e_base / m = I / m.

Numerical check: across 200 random poses on Hopper, HalfCheetah and Walker2d,
the largest deviation of m M^-1 J^T from the base-translation matrix is 4e-14.

Consequence for the architecture: the Newton layer needs only J(q), whose base
columns are exactly I. It needs no mass matrix and no linear solve, adds about
2 ms per batch of 400 on the laptop GPU, and never changes joint velocities.
The physics fixes where the correction goes; the network decides everything
else.

### Principle: constrain the conserved quantity the reward depends on

Stage 2 shows that energy, the standard physics prior (HNN, LNN,
port-Hamiltonian world models), does not bound the reward that gets exploited.
Each continuous symmetry gives a conserved quantity (Noether), which can change
only through an external port with a physical sign or cone constraint:

| Symmetry | Conserved quantity | Port constraint |
|---|---|---|
| Spatial translation | Linear momentum | Contact force in the friction cone |
| Rotation | Angular momentum | Contact torque with centre of pressure inside the support polygon |
| Time translation | Energy | Actuator work in, dissipation non-negative |

Gauss-Noether layer: the minimal kinetic-metric correction of the predicted
velocity subject to all three port constraints. Momentum constraints are linear
in v' and energy is an ellipsoid in v', so this is a small convex QP and is
closed form for one constraint at a time. Prediction for the paper: the
constraint that bounds the reward (here linear momentum) does most of the work
against exploitation.

Plan if it passes. Build a Newton (centroidal) projection layer. Internal forces
cannot move the COM, so the minimal correction in the kinetic-energy metric
that brings COM momentum back into the friction cone is
dv = m M^-1 J_com^T dv_com. This uses the floating-base identity
J_com M^-1 J_com^T = I / m. Then compare against unconstrained models and
ensembles on real return, overestimation and compute.

## Stage 4 result: the layer does not help at planning time (pivot condition met)

`analyze4.py`, seeds 10-14, results in `results/stage4_analysis.json`.
Reward per step over the last 2 iterations (mean, std over seeds),
overestimation of planned returns, minutes per run (5 runs shared the GPU):

| Env | Method | Reward/step | Overestimate | Minutes |
|---|---|---|---|---|
| HalfCheetah | single | 0.13 (0.14) | 24.3 | 6 |
| HalfCheetah | newton | 0.15 (0.23) | 28.1 | 18 |
| HalfCheetah | pets | 0.51 (0.21) | 14.1 | 18 |
| HalfCheetah | pets_newton | 0.28 (0.14) | 21.2 | 35 |
| Hopper | single | 2.10 (0.16) | 5.5 | 8 |
| Hopper | newton | 2.06 (0.10) | 4.8 | 41 |
| Hopper | pets | 2.11 (0.19) | 2.2 | 66 |
| Hopper | pets_newton | 2.18 (0.12) | 3.4 | 36 |

- P1 fails. newton - single: HalfCheetah +0.01, CI [-0.26, 0.31]; Hopper
  -0.05, CI [-0.10, 0.01].
- P2 fails. On HalfCheetah the layer *raises* overestimation in all 5 seeds
  (single - newton = -3.8, CI [-6.6, -1.0]). Hopper: 3 of 5 seeds.
- P3 fails on HalfCheetah (newton is below pets, CI [-0.58, -0.05]) and holds on
  Hopper, where no method separates.
- P4 fails. On HalfCheetah the layer makes pets worse (-0.24, CI [-0.35, -0.11]).
  Hopper: +0.07, CI [-0.01, 0.12], 4 of 5 seeds positive, not significant.

The pivot condition is met. The layer is not neutral on HalfCheetah: it
significantly increases overestimation and hurts pets. A layer that removes
fake momentum should not be able to do that, so something in the planner-layer
loop is being exploited.

## Stage 4b: why the layer backfires (diagnostic, fixed before running)

Amendment to the stage 4 plan. The planned next step was to train the model
through the layer. The tolerance is the 99.9th percentile of real violations,
so on data the layer is close to the identity and training through it should
change almost no gradients. D0 checks this first. If D0 holds, training through
the layer is expected to equal newton and is skipped in favour of the cause.

Two candidate causes:
(a) The projection becomes an optimisation target. Euclidean projection onto
the friction cone moves an infeasible force to the cone boundary, and from
outside the cone it can *add* forward velocity (fx < -mu fz is pulled up to
-mu fz) and vertical velocity (the edge ray raises fz). CEM selects action
sequences whose model errors the projection turns into favourable
boundary-saturating motion.
(b) Looseness. The cone allows mu g = 3.9 m/s^2 of COM acceleration on
HalfCheetah. A poorly trained robot accelerates far less, so most fake return
can be physically possible for *some* action sequence, just not this one. A
constraint on (s, s') that ignores the action cannot remove it.

Protocol (`diag4b.py`): fresh seeds 20-24, HalfCheetah and Hopper. 10k random
steps, ensemble trained as in stage 4, then 150 steps of single-model MPC. Every
10 steps, plan from the same state twice with CEM: once without the layer
(single plan) and once with it (newton plan). For each plan, roll out member 0
without the layer (R_raw), with the layer at the calibrated tolerance
(R_layer), with the layer at zero tolerance (R_proj0), and in the simulator
(R_real).

D0. On its own training inputs, the layer changes member 0's predictions on
fewer than 2% of transitions (mean over seeds, both environments).
D1 (projection exploited). On newton plans, mean R_layer - R_raw > 0 in at
least 4 of 5 seeds (HalfCheetah).
D2 (layer works as a critic). On single plans, mean R_layer - R_raw < 0 in at
least 4 of 5 seeds (HalfCheetah).
D3 (looseness). On single plans with R_raw - R_real > 1, the median share of
the overestimation that the zero-tolerance cone removes,
(R_raw - R_proj0) / (R_raw - R_real), is below 0.25 (HalfCheetah, pooled).

Reading. D1 and D2 together mean the layer is a good critic but a bad
corrector. D3 means state-only conservation constraints cannot remove most of
the exploited return, and a useful physics constraint must involve the action.
Hopper is reported with the same statistics but is not used for the verdicts,
because its overestimation is small.

### Stage 4b result

`analyze4b.py`, seeds 20-24, results in `results/stage4b_analysis.json`.

- D0 fails. The layer changes 5.6% (HalfCheetah) and 6.5% (Hopper) of member
  0's predictions on its own training inputs. Training through the layer is
  not a no-op, so the stage 4 pivot is run as planned (P5 below).
- D1 fails at the 4/5 bar. On newton plans the layer *adds* imagined return in
  3 of 5 HalfCheetah seeds (+3.3, +8.4, +14.1; the other two -0.5, -2.0). In
  the largest case the summed forward correction is +5.7 m/s and the summed
  vertical correction +10.8 m/s over a 15-step plan. The planner can exploit
  the projection, but not in every seed.
- D2 holds. On single plans the layer lowers the imagined return in 5 of 5
  seeds (-2.1 to -11.7) on both robots.
- D3 fails, informatively. Projecting with zero tolerance removes a median 48%
  (IQR 27-85%) of the overestimation on HalfCheetah (73 probes). On Hopper it
  removes 2%: Hopper's exploited return is not unsupported momentum.

Reading: on HalfCheetah, Newton's law is a good critic of plans made without
it but a poor corrector inside the planner. On Hopper it is irrelevant.

### P5: train through the layer (the pre-registered pivot), fixed before running

newton_train vs single, seeds 10-14 (paired with the stage 4 single runs, same
protocol). P5 holds if newton_train beats single on reward (CI > 0) in at least
one environment with no significant loss in the other, or reduces
overestimation against single in at least 4 of 5 seeds in both environments.
If P5 fails, the Newton layer as a corrector is closed and reported as a
negative result.

## Stage 5a: does action-coupled physics capture the exploited return? (kill test, fixed before running)

Every constraint so far (energy, centroidal momentum) is a condition on
(s, s') alone. It cannot stop a model from claiming that *this* action produces
an outcome that is physically possible only for some other action. D3 shows
the centroidal cone removes 48% of the exploited return on HalfCheetah and 2%
on Hopper.

Known robot, unknown world. A robot's URDF gives M(q), bias forces b(q, v) and
the actuator map B. What a robot does not know is its contacts. Over one
control step,

    v' = v_free(q, v, a) + R(q, v) lambda,   lambda in admissible contact impulses

where v_free is the robot's motion under action a with no contact (exact, from
the URDF), R maps contact and joint-limit impulses to velocity change, and
lambda is the only unknown. Levels of physics knowledge, each a set of
admissible v':

- L1: centroidal friction cone (the Newton layer, stage 4).
- L2: robot known, contacts only at points that touch the floor, impulses
  otherwise free (an affine subspace).
- L3: L2 plus unilateral, friction-cone contact impulses and one-sided joint-limit
  impulses (a polyhedral cone, solved as NNLS).

The projection of a predicted v' onto L2 or L3 in the kinetic metric is
Gauss's least constraint with the network's prediction as the target. In
flight it returns v_free exactly: the model then has no freedom at all.

For this kill test, M, b, v_free, R and contact detection come from MuJoCo
evaluated at the (possibly imagined) state, standing in for a URDF and a
rigid-body library. No new networks. Contacts: floor contacts within 3 cm at q
or at the predicted q'. Joint limits: within 0.05 rad. R is the exact response
of the contact-free robot over the control step to an impulse at its start
(finite differences).

Protocol (`physics5.py`): seeds 20-24, HalfCheetah and Hopper, the stage 4b
probe protocol, single plans only. Real transitions: 20k under random
correlated actions.

A1 (tight). Unexplained velocity ||v' - P_L3(v')||_M / sqrt(m): the median on
real transitions is at least 10x smaller than the median over imagined steps
of single plans (each environment).
A2 (power). On single plans with R_raw - R_real > 1, the median share of
overestimation removed by L3 projection, (R_raw - R_L3) / (R_raw - R_real), is
above 0.75 on HalfCheetah and above 0.5 on Hopper.
A3 (ordering, exploratory). Share removed: L1 < L2 <= L3.

Kill. If A2 fails in both environments, action-coupled physics does not capture
the exploited return either. The architecture line stops and the paper is the
negative result (stages 2-5). If A1 fails in an environment, the one-step model
is too coarse there (HalfCheetah's control step is 0.05 s with stiff joint
springs) and that environment is reported as out of scope for the layer.

Amendment, made on real transitions only, before any imagined data was
evaluated. An impulse at the start of the step does not explain HalfCheetah:
the real L3 residual had median 0.12 vs 1.15 for the predictor v' = v. Its 0.05 s
step has 5 substeps and stiff joint springs, which rotate an impulse's effect
within the step. Impulses may now land at the start of any substep, with the
same cone in each. Real-transition L3 residual (median / p90 / p99), against
the predictor v' = v (median):

| Env | Real L3 | v' = v |
|---|---|---|
| Hopper | 0.0003 / 0.0015 / 0.0046 | 0.34 |
| HalfCheetah | 0.0002 / 0.041 / 0.67 | 1.03 |

With substep slots, L2 has more columns than velocity dimensions and is
vacuous (real residual 0 at p99 in both). A3 is therefore uninformative about
L2, and all physics content sits in the sign and cone constraints of L3.

### Stage 5a result: kill criterion not met, action-coupled physics captures the exploit

`analyze5a.py`, seeds 20-24, results in `results/stage5a_analysis.json`.

| | HalfCheetah | Hopper |
|---|---|---|
| A1: imagined / real L3 residual (median, per seed) | 999-2944x | 158-886x |
| A2: median share of overestimation removed by L3 | 0.94 (IQR 0.66-1.16), 73 probes | 0.70 (IQR 0.27-0.91), 50 probes |
| Share removed by L1 (Newton cone) | 0.30 | 0.008 |
| Mean overestimation: raw / L1 / L3 | 16.7 / 10.9 / 1.8 | 11.7 / 10.9 / 5.4 |

- A1 holds in every seed of both environments.
- A2 holds in both environments, which is above the pre-registered bar.
- A3 fails, as expected after the amendment: L2 is vacuous and removes no
  more than L1 (0.20 and 0.003).

Reading. Given the action, the robot's own dynamics plus unilateral friction
contacts explain real transitions to about 3e-4 and rule out most of what the
planner exploits. Conservation laws alone (L1) rule out 30% on HalfCheetah and
almost nothing on Hopper. The difference is the action: L3 knows what the
commanded torques can do, and L1 does not.

Next (stage 5b): a batched GPU version of the L3 layer (`robot_torch.py`).
URDF kinematics, the mass matrix, gravity and Coriolis are computed in closed
form for planar robots, with the linearised in-step response and FISTA for the
NNLS. It must reproduce the exact-MuJoCo residuals on real data before it is
used in a planner.

## Stage 5b: does the L3 contact layer improve model-based RL? (fixed before running)

GPU layer (`robot_torch.py`). The robot model is computed in closed form from
the MuJoCo model file and matches MuJoCo's M, bias forces and point Jacobians
to 1e-7. Free motion is exact on HalfCheetah (Euler) and within 0.1% on Hopper
(RK4 vs semi-implicit Euler). In-step impulse response uses the linearised
contact-free substep with M fixed. The NNLS is solved by FISTA, 50 iterations.
The layer runs as a CUDA graph.

Configuration, chosen on real transitions only (tightness and speed, no RL
outcomes seen):

| Env | Contacts | Impulse slots | Real residual median / p99 | v' = v median | ms per call, batch 400 |
|---|---|---|---|---|---|
| Hopper | 4 lowest candidates | substep 0 | 0.0017 / 0.014 | 0.35 | 12.5 |
| HalfCheetah | 6 lowest candidates | substeps 0, 2, 4 | 0.015 / 0.68 | 1.06 | 48 |

Tolerance 0, as in the stage 5a kill test: every imagined velocity is
projected. Positions come from the model.

Method l3: the stage 4 protocol (single model, CEM-MPC, seeds 10-14, 6
iterations of 400 steps after 10k random steps), with the L3 layer applied to
every imagined step. It is compared, paired by seed, with the stage 4 single
and pets runs. The tests are the ones the Newton layer failed (P1-P3), so the
two layers compare directly.

Q1. l3 beats single on reward: mean paired improvement > 0 with a 95%
bootstrap CI excluding 0 in at least one environment, and no significant loss
in the other.
Q2. l3 reduces mean overestimation against single in at least 4 of 5 seeds,
per environment.
Q3. l3 (one model) matches pets (five models): the CI of (l3 - pets) includes
0 or lies above it, per environment.

Kill. If Q1 and Q2 both fail in both environments, the L3 constraint is a
good critic but does not help a planner that optimises through it (the stage 4
failure mode). The fallback, fixed now, is l3 as a critic: CEM scores the
candidates with the raw model, and the top 80 are re-scored through the layer
before elites are chosen. It is tested on the same Q1-Q3.

### Theory: reward width of an admissible set (post hoc, explains stages 4b and 5a)

Setting: a projection layer P onto an admissible set C(s, a) of next
velocities, a linear reward r = w^T v' (forward base velocity, plus a constant
on Hopper), and true next velocity y in C (real residuals: stage 5a, A1).

1. Projection never hurts one step. P is the metric projection onto a closed
   convex set containing y, so ||P(x) - y||_M <= ||x - y||_M, and the one-step
   reward error satisfies |w^T (P(x) - y)| <= ||w||_{M^-1} ||x - y||_M.
2. What the planner can exploit is the *width* of C along w:
   W(C, w) = sup_{v in C} w^T v - inf_{v in C} w^T v.
   If W is small, every admissible prediction has nearly the true reward, so no
   model error can be turned into fake reward, whatever the planner selects.
   If W is large, the planner can select actions whose errors fall inside C in
   the reward direction. The projection then leaves them untouched and can pull
   outside errors onto the favourable face of C (stage 4b, D1).
3. The centroidal set has unbounded reward width. The base columns of J_com are
   the identity, so v_base = v_com - J_rest qdot_rest. Any predicted joint
   velocity moves the base relative to the COM without changing COM momentum
   ("swimming": legs swing back, torso surges forward). With r = w^T v_base,
   W(C_L1, w) is limited only by how fast the model lets the joints move, which
   C_L1 does not constrain. This is why the Newton layer cannot bound the
   exploited return, and its correction (a pure base shift, by the
   floating-base lemma) even supplies the mechanism.
4. The action-coupled set ties every coordinate to the torques. In flight C_L3
   = {v_free(q, v, a)} and W = 0. In contact, W is bounded by the reward
   component of what admissible contact impulses can do, M^-1 J_c^T lambda.
   The cone bounds direction, not magnitude. A no-launch bound on the normal
   impulse (the contact may only stop the approach velocity) would make W
   finite. It is the natural next tightening, and an ablation for the paper.

Status: 1 is standard. 2-4 explain why L3 removes more exploited return than L1
(stage 5a) but were written after seeing the data. They are explanation, not a
pre-registered test.

### Stage 5b: run notes and fallback details (2026-11-06, before any complete stage 5b run)

- Disclosure. A first launch was interrupted when the session ended. Its only
  output was iteration 0 of Hopper l3 seed 10 (reward 2.17 per step,
  overestimate 11.2, 762 s). Iteration 0 is not scored, and the seed was
  rerun from scratch. Nothing else from stage 5b was seen.
- Fallback l3_critic (implemented in `mbrl_compare.py`, run only if the kill
  condition is met). Every CEM iteration scores 400 candidates with member 0
  without the layer, keeps the 80 best, re-scores them through the L3 layer,
  and takes the 40 elites from those. Its overestimate is the
  layer-projected imagined return of the executed plan minus its real return,
  measured the same way as for l3.
- Queue order: Hopper l3, HalfCheetah l3, then the P5 newton_train runs. At
  most 2 processes, because of the Windows memory limit.

## Stage 5c: a third robot, Walker2d-v5 (fixed before running)

Purpose: check that the stage 5b result is not specific to two robots.
Walker2d is planar with two legs (9 dof), uses its true unclipped state, and
gets the Gymnasium reward (forward velocity + 1 healthy - 1e-3 |a|^2).
Episodes end when z leaves (0.8, 2.0) or |torso angle| >= 1.

Layer configuration, chosen on 20k real random transitions only. Search
K in {4, 6, 8} lowest contact candidates and impulse slots in {(0), (0, 2)}.
Pick the cheapest setting (fewest columns, then fewest slots) whose
real-transition median residual is at most 2% of the v' = v median. The
existing robots meet this bar (Hopper 0.5%, HalfCheetah 1.4%). If no setting
meets it, Walker2d is out of scope for the layer, and that is reported.

Runs: single, pets and the stage 5b method on seeds 10-14, with the stage 4
protocol. The stage 5b method is l3 if the stage 5b kill condition is not
met, and l3_critic otherwise. Tests: Q1 (reward CI > 0), Q2 (less
overestimation in at least 4 of 5 seeds) and Q3 (CI against pets includes 0
or lies above it), on Walker2d alone. They are reported alongside stage 5b
and are not pooled with it.

### Stage 5b interim (2 of 5 Hopper seeds; verdicts wait for all seeds)

Hopper l3 seeds 10 and 11 scored 2.49 and 2.49 reward per step, against 1.96
and 1.99 for single on the same seeds. Their overestimation was higher than
single's: 8.3 vs 5.8 and 8.2 vs 4.4. Nothing is decided on this. Q1 to Q3 are
tested on all 5 seeds, as fixed.

Hypothesis, written now before the remaining seeds: the layer projects
velocities but keeps the model's positions. Hopper's reward includes +1 per
healthy step, and healthy depends only on positions (z, torso angle), so a
planner can still exploit position errors to stay alive in imagination. The
propagator already gives each impulse's effect on positions (the q rows of
Phi^(k-s) start). A full-state projection is therefore a direct extension. It
would be a new pre-registered stage, not a change to 5b.

### Stage 5b, Hopper complete (5 of 5 seeds; HalfCheetah running)

| Hopper, seeds 10-14 | Reward/step (last 2 iters) | Mean overestimate |
|---|---|---|
| single | 2.10 (seeds 1.96, 1.99, 2.30, 1.96, 2.30) | 5.5 |
| newton | 2.06 | 4.8 |
| l3 | 2.47 (2.49, 2.49, 2.38, 2.45, 2.54) | 7.2 |
| pets (5 models) | 2.11 | 2.2 |

- l3 - single reward: +0.36, CI [0.20, 0.51], 5 of 5 seeds positive. This is
  the Hopper half of Q1. The final Q1 verdict also needs "no significant loss
  on HalfCheetah".
- Q2 fails on Hopper. l3 *raises* mean overestimation: lower than single in
  only 1 of 5 seeds, single - l3 = -1.6, CI [-2.9, -0.1].
- Q3 holds on Hopper, and goes beyond matching: l3 (1 model) - pets (5 models)
  = +0.36, CI [0.12, 0.51], 4 of 5 seeds.
- Exploratory, not pre-registered. Over the last 2 iterations, l3
  overestimates less than single in 4 of 5 seeds (CI includes 0). The higher
  all-iteration mean comes from early iterations (seed 11, iteration 1:
  29.7).

Reading so far: on Hopper, physics inside the planner gives the reward gain
the Newton layer never did, and one model beats five. It does not make the
imagined return more honest, which fits the position hypothesis above.

## Stage 6: full-state projection (fixed before running; written after Hopper 5b, before any HalfCheetah 5b result)

Motivation: the stage 5b Hopper result and the position hypothesis. The l3
layer fixes velocities, but positions come from the network, and Hopper's
alive bonus depends only on positions. Method l3q (`project_q=True`) uses the
same impulses beta and sets q' = q_free + R_q E beta. Positions are then the
robot's own physics too, and the network only chooses contact impulses.

Check on real transitions first (`calibrate_l3.py`-style, same 20k data):
the median position residual of q' = q_free + R_q E beta against the real q'
must be at most 2% of the median |q' - q| (Euclidean over observed
coordinates). If not, l3q is out of scope on that robot, and that is reported.

Runs: l3q, seeds 10-14, on Hopper and HalfCheetah, with the stage 4 protocol
and the stage 5b layer configuration.

R1 (the hypothesis). l3q overestimates less than l3 in at least 4 of 5 seeds
on Hopper (mean over all iterations, as in Q2).
R2. l3q overestimates less than single in at least 4 of 5 seeds on Hopper
(Q2 passed).
R3. l3q does not lose reward against l3: the CI of (l3q - l3) is not entirely
below 0, per environment.
HalfCheetah is reported with the same statistics. Its alive bonus is absent,
so R1 is only expected on Hopper.

Kill: if R1 fails, the position hypothesis is wrong. Hopper's extra
overestimation then has another cause, and the paper reports 5b as it is.

### Stage 5b run note: HalfCheetah seed 10 crashed and is rerun

HalfCheetah l3 seed 10 died at iteration 4 with "CUDA error: out of memory".
Free Windows commit memory had fallen to 0.25 GB because other workloads
started on the same machine. The crash log is kept in
`logs/crash_HalfCheetah-v5_l3_10_oom.log`. Its partial iterations (reward per
step 0.21, 0.30, 0.39, 0.09) are not used. The seed is rerun from scratch, and
runs are deterministic per seed. Seed 12 was stopped at iteration 0 to free
memory and is also rerun. Runs now go one at a time (`logs/worker2.sh`,
`logs/queue2.txt`).

## Stage 7: is it the robot model or the contact cone? (fixed before running, 2026-11-07)

Closest prior work, from a literature check on 2026-11-07:
- Semi-structured models: Levy, Westenbroek and Fridovich-Keil (CoRL 2024,
  arXiv 2410.09163), and the physics-informed world model of Huang et al.
  (ICLR 2026, arXiv 2601.21363). Both use known rigid-body dynamics
  (M, C, G, B) plus a *learned, unconstrained* external generalised force
  tau^e = J^T F + tau_d. Neither imposes unilateral contact or friction cones.
  Neither analyses planner exploitation.
- An unconstrained generalised force can produce any next velocity, so as a
  constraint this structure is vacuous: reward width is unbounded (our
  hierarchy, level L2 or weaker). Our claim is that the unilateral cone, not
  the rigid-body structure, is what stops exploitation. Stage 7 tests this
  directly.

Methods, with the stage 4 protocol, seeds 10-14, member-0 planning:
- ss: residual-physics world model. The prediction is
  free(s, a) + NN(s, a), where free is the robot's contact-free motion over
  the control step from its model file (`FreePath`, the same closed-form
  dynamics as the L3 layer). It uses the same 5-MLP ensemble, inputs,
  normalisation and training as single, with target s' - free(s, a). This
  stands in for Levy et al.'s model inside our pipeline (one-step loss, no
  history encoder).
- ss_l3: ss with the L3 layer after every imagined step.

Tests, per environment (Hopper, HalfCheetah; Walker2d if stage 5c runs l3):
- S1. l3 vs ss on reward, paired bootstrap CI. Reported either way. S1
  "favours the cone" if the CI of (l3 - ss) is above 0.
- S2. ss_l3 beats ss on reward (CI > 0) in at least one environment, with no
  significant loss elsewhere. The layer then adds value on top of
  structured models.
- S3. Overestimation: ss vs single and ss_l3 vs ss, counted in seeds (4 of 5
  bar).

Reading: if ss matches l3, the robot model is doing the work, and the
contribution narrows to the analysis. If l3 beats ss and S2 holds, the
unilateral cone is the active ingredient, and the layer complements
semi-structured models.

### Stage 5b run note: seed 10 rerun killed by my smoke test (01:09, 2026-11-07)

The first rerun of HalfCheetah l3 seed 10 died about 8 minutes after starting,
with no output. The cause was a smoke test I started at 01:08. It created a
CUDA context, because `CUDA_VISIBLE_DEVICES=""` did not take effect through
the venv launcher, and commit memory was already near the limit. The seed
is queued again (`hc_l3_10_retry`, via `logs/run_job2.sh`, which marks a job
done only if its result file exists). From now on, no torch process runs
beside a training run, including "CPU-only" tests. Tests go through the
queue.

### Calibration results (2026-11-07, 06:05-06:08, real transitions only)

- Stage 5b settings, re-checked on 20k real random transitions: velocity
  residual 0.43% (Hopper) and 1.29% (HalfCheetah) of the v' = v median. Both
  pass, as before.
- Stage 6 gate (positions): the median position residual is 8.3% (Hopper)
  and 2.7% (HalfCheetah) of the median |q' - q|. Both are above the 2% bar.
  As fixed, l3q is out of scope on both robots and stage 6 is not run. The
  position hypothesis stays untested.
  - Post hoc reading, not tested: the velocity after an impulse does not
    depend on when it acts inside the control step, but the position does. With
    one impulse slot, every impulse acts at substep 0. On Walker2d, a second
    slot cut the position error from 25% to 10% at the same velocity error.
  - A position-accurate layer would need positions inside the projection
    objective, not only in its output. That is not pre-registered and not
    run now.
- Stage 5c (Walker2d): no setting meets the bar. The velocity residual is
  4.9% of v' = v for every K in {4, 6, 8} and both slot sets. By the fixed rule,
  Walker2d is out of scope for the layer.
  - The residual does not change with K or slots, so the missing physics is
    probably not the number of contacts. A diagnostic (`logs/diag_l3.py`)
    splits the real transitions by what MuJoCo's solver did: nothing,
    contact, joint limit, or both.
  - If it finds a defect in our robot model (a large residual in steps with no
    constraint force at all), the defect is fixed, disclosed here, and the
    calibration is rerun with the same rule. The rule itself is not changed.
  - No Walker2d run with the layer has been made. Walker2d single seed 10 (no
    layer) is running. The other Walker2d runs wait for the diagnostic.

### Stage 5b run note: HalfCheetah seeds 13 and 14 died overnight

- Seed 13 stopped after iteration 2 (02:27), with no Python error.
- Seed 14 died at start (02:37).
- The old `run_job.sh` marked both as done.
- The seed 10 rerun, which started at 02:40, finished at 06:05.
- Likely cause: commit memory exhaustion from other workloads (no error
  text survives).
- Seed 13's partial iterations (reward per step 0.19, 0.18, 0.10) were seen
  and are not used.
- Both seeds are queued again with `run_job2.sh`, next after the
  diagnostic.

### Stage 5c diagnostic result and fixes (2026-11-07, written before the rerun calibration)

`logs/diag_l3.py` was run on the calibration data. The output is in
`results/diag_walker2d_1.log` and `results/diag_hopper_1.log`.

| Walker2d, K=4, slot 0 | share | L3 residual median | free-motion residual | v' = v |
|---|---|---|---|---|
| no constraint force | 2% | 0.027 (Euler) / 0.000 (RK4) | 0.030 / 0.000 | 0.98 |
| contact only | 3% | 0.032 / 0.012 | 0.67 | 0.90 |
| joint limit only | 43% | 0.040 / 0.046 | 0.79 | 0.85 |
| contact + limit | 51% | 0.039 / 0.041 | 1.08 | 0.71 |

Two defects were found:

1. Integrator. The layer's free motion used semi-implicit Euler, while
   MuJoCo integrates Hopper and Walker2d with RK4. On Hopper this costs 0.4%,
   because its joints have armature 1. Walker2d's joints have armature 0.01
   and move about 100 times faster, so the cost there is 3% of v' = v in
   constraint-free steps. With MuJoCo's RK4 (`PlanarRobot(rk4=True)`), free
   motion is exact on both robots (0.0000).
2. Joint-limit activation. Contacts count as active if they are near the floor
   at the start *or* the end of the step, but joint limits counted only at
   the start. Walker2d's light feet reach their ±45° limits within one step.
   Joint limits are active in 94% of its random transitions, and the leftover
   residual sits on the two foot joints (median 0.063 and 0.051 rad/s, against
   at most 0.031 elsewhere). The fix treats limits like contacts: active if
   near at either end (`ContactLayer(limit_end=True)`).

Both are fixes to the layer's physics, found on real transitions only. No RL
outcome of the layer on Walker2d has been seen.
- The calibration is rerun with the same rule and the same grid, using
  `--rk4 --limit-end`. The original result is kept in
  `results/l3_calibration_Walker2d-v5_stage5c_original.json`.
- If no setting meets 2%, Walker2d stays out of scope.
- Hopper and HalfCheetah keep the stage 5b layer (both options off), because
  their stage 5b runs used it.
- The diagnostic rerun reports the fixed layer on Hopper for reference. The
  paper will state per robot which layer was used.

## Stage 8: a 3D floating-base robot, Ant-v5 (fixed before any Ant calibration or run, 2026-11-07)

Purpose: the planar-only objection. Ant has a free-floating 3D base
(quaternion), 8 hinges, four legs and 3D friction.

Layer:
- `robot3d.SpatialRobot`, the exact rigid-body model read from the model
  file, in the same closed form as the planar model (Jacobian sums for M and
  bias), with MuJoCo's generalised velocities (free-joint angular velocity
  in the body frame).
- Free motion is integrated as MuJoCo does it (RK4 with its quaternion
  update), the lesson of the stage 5c diagnostic.
- MuJoCo's pyramidal friction cone for condim 3: 4 edges, z +- mu x and
  z +- mu y.
- Joint limits active at either end of the step (`limit_end=True`).
- Contact candidates: the lowest point of every sphere and capsule end
  sphere, 25 on Ant.
- `ContactLayer` is generalised, and on the planar robots its output is
  checked to be bit-identical to the previous version.

Gate 1 (code correctness, `logs/test_robot3d.py`): on random states, M, the
generalised force, contact points and Jacobians, and contact-free motion over
one substep and over one control step must match MuJoCo to 1e-4 relative
(float32). Failures are bugs in our code and are fixed before calibration.

Task: the state is qpos[2:] plus qvel (27 numbers). Reward: forward velocity
+ 1 - 0.5 |a|^2, which is Gymnasium Ant-v5 without its contact cost, because
contact forces are not in the state. Episodes end when z leaves [0.2, 1.0] or
the state is not finite.

Gate 2 (calibration, real transitions only): the stage 5c rule. K is chosen
from {4, 6, 8} lowest candidates and impulse slots from {(0), (0, 2, 4)}, since
Ant's control step is 5 substeps, as on HalfCheetah. Pick the cheapest setting
whose median residual is at most 2% of the v' = v median on 20k random
transitions. If none qualifies, Ant is out of scope, and that is reported.

Runs: single, pets and the stage 5b method (l3, or l3_critic if the stage 5b
kill condition is met), on seeds 10-14. The protocol is stage 4 unchanged:
10k random steps, then 6 iterations of 400 MPC steps; CEM 400/40/5;
horizon 15. If compute allows, ss and ss_l3 are added (stage 7 tests).

Tests on Ant alone, reported next to the other robots and not pooled:
- Q1: l3 - single reward, CI > 0.
- Q2: lower mean overestimation in at least 4 of 5 seeds.
- Q3: the l3 - pets CI includes 0 or lies above it.
- S1 and S2, if the ss runs are made.

### Run note: laptop sleep (2026-11-07)

The machine slept from 06:29 to 13:15 (Windows power events). HalfCheetah l3
seed 13 paused for that time and resumed on wake; its iteration 0 shows
24781 s of wall-clock for this reason. Its iteration 0-2 numbers are identical
to the earlier interrupted run of the same seed (deterministic per seed).

Queue order after seed 13 (one job at a time): Walker2d diagnostic and
recalibration (fixed layer), stage 8 gate 1 (`logs/test_robot3d.py`),
HalfCheetah l3 seed 14, stage 7 on Hopper (ss, ss_l3), Walker2d single and
pets (gated on its calibration), Walker2d l3 (gated on calibration and on
stage 5b being complete with its kill condition not met, `logs/gate_5b.sh`),
Ant calibration (gated on gate 1), Ant single, l3 and pets (gated on its
calibration), then stage 7 on HalfCheetah.

### Stage 5c, second diagnostic (2026-11-07, 14:15; written before the tests below run)

With RK4 free motion and limits active at either end of the step, Walker2d's
velocity residual is 4.8% of v' = v (K=4, slot 0; the same for every K and
slot set). The free-motion error in constraint-free steps is now 0.0000, and
the contact-only steps improved from 0.032 to 0.013, but 94% of random
transitions involve joint-limit forces and their residual stays at 0.039-0.043.
Per coordinate, the leftover sits on the two foot joints (0.041 and 0.051
rad/s median) and the torso (0.029). Output: `results/diag_walker2d_2.log`,
`results/l3_calibration_Walker2d-v5_fix1.json`.

Two hypotheses, tested next on the same data, in this order:
1. Solver. The foot joints have armature 0.01 against 1 on Hopper, so the
   NNLS Gram matrix is badly conditioned and 50 FISTA iterations may not have
   converged in the foot directions. Test: FISTA 150 and 300 at K=4, slot 0.
2. Mid-step limit hits. A foot at 20 rad/s moves 0.16 rad in one 8 ms step, so
   a limit can be hit and left within the step while both end states are more
   than 0.05 rad clear of it. Test: activation margin 0.3 rad.

Rule (`logs/cal_walker_auto.sh`): the first of FISTA 150, FISTA 300, margin
0.3, both, that brings K=4 / slot 0 under 2% is taken as the layer fix, and the
full grid is rerun with it under the unchanged 2% rule. If none passes,
Walker2d is out of scope for the layer and that is reported. Hopper and
HalfCheetah keep FISTA 50 and margin 0.05, as run.

Stage 8, gate 1: the first run of `logs/test_robot3d.py` passed the planar
check (bit-identical, 0.000e+00 on both robots) and stopped on a MuJoCo 3.17
API change (`mj_fullM` signature) before any Ant comparison. Fixed; rerun
queued.

### Stage 5b complete (2026-11-07, 15:05): HalfCheetah 5 of 5 seeds, verdicts on Q1-Q3

| HalfCheetah, seeds 10-14 | Reward/step (last 2 iters; per seed) | Mean overestimate | Minutes per run (median) |
|---|---|---|---|
| single | 0.13 (0.18, 0.22, -0.02, 0.32, -0.04) | 24.3 | 6 |
| newton | 0.15 (0.23, -0.15, 0.55, 0.01, 0.09) | 28.1 | 18 |
| l3 | 0.28 (0.29, 0.08, 0.21, 0.42, 0.39) | 21.3 | 206 |
| pets | 0.51 (0.77, 0.24, 0.29, 0.66, 0.61) | 14.1 | 18 |

Minutes per l3 run by seed: {10: 206, 11: 212, 12: 41, 13: 459, 14: 39} (seed 13 includes the 6.75 h sleep pause).

Verdicts (`results/stage5b_analysis.json`, paired bootstrap over seeds):
- Q1 HOLDS. l3 - single on Hopper +0.36, CI [0.19, 0.51], 5 of 5. On
  HalfCheetah +0.14, CI [-0.02, 0.30], 4 of 5: positive but not significant,
  and no significant loss. l3 doubles the single model's HalfCheetah reward
  (0.13 -> 0.28) without reaching significance at 5 seeds.
- Q2 SPLIT. HalfCheetah: l3 overestimates less than single in 4 of 5 seeds
  (single - l3 = +3.0, CI [-0.1, 6.1]) -> holds. Hopper: 1 of 5 -> fails, as
  reported before.
- Q3 SPLIT. Hopper: l3 beats 5-model pets (+0.36, CI [0.12, 0.51]) -> holds.
  HalfCheetah: l3 - pets = -0.24, CI [-0.36, -0.14], 0 of 5 -> fails. One
  projected model does not match five unprojected ones on HalfCheetah.
- Kill condition (Q1 and Q2 both fail in both environments): NOT met. The
  method for stages 5c and 8 is l3; l3_critic is not run.

Reading: the action-coupled layer does what the conservation layer could not:
it raises real reward on both robots (significantly on one) and lowers
overestimation on the robot where the Newton layer raised it. It does not
replace an ensemble on HalfCheetah, and it does not make Hopper's imagined
returns more honest. Cost: a clean HalfCheetah l3 run takes about 40 min
(seeds 12 and 14, run alone) against 18 for pets and 6 for single; seeds 10
and 11 ran beside a second worker and seed 13 through the sleep pause, which
is why the median above is 206. On Hopper l3 takes 43 min against 66 for pets.
The paper reports the clean numbers.

Not pre-registered, noted as a candidate only: pets_l3 (every member
projected) would test whether the layer complements an ensemble. At 5x the
layer calls it costs about 4 h per Hopper run and 8 h per HalfCheetah run,
so it is not queued now.

### Stage 5c, third diagnostic result and a final pre-registered test (2026-11-07, 15:35)

Exact NNLS (scipy, active set) on the same 20k Walker2d transitions, K=4,
slot 0, RK4, limits at either end: residual 3.96% of v' = v (margin 0.05) and
3.78% (margin 0.3), against 4.77% / 5.10% for FISTA 50 and 4.04% / 3.90% for
FISTA 50 with column normalisation. The solver is therefore not the defect:
the admissible set itself leaves 4% of the real velocity change unexplained.
Output: `results/diag_walker2d_3_nnls.log`. By the rule of the second
diagnostic, Walker2d is out of scope as it stands.

One approximation of the layer remains that the paper already states: the
impulse response uses M, the contact Jacobians and the limit directions at
the *start* of the step, for every impulse slot. Walker2d's feet rotate up to
0.3 rad within one 8 ms step, so the response of an impulse applied later in
the step is evaluated at the wrong configuration, and a second slot adds no
information (its column is nearly the same as slot 0's, which is why the
slots made no difference above). Option `slot_config=True` evaluates each
slot's columns and M at the free motion's own configuration at that substep
(exact for slot 0, so the default path is unchanged).

Final test, fixed now: probe K=4 with slots (0, 2) and (0, 1, 2, 3), FISTA
150, under the 2% rule (`logs/cal_walker_cfg.sh`). If a probe passes, the
full grid K in {4, 6, 8} x those slot sets is rerun with slot_config under
the unchanged rule, and this is disclosed as the third layer fix found on
real transitions. If no probe passes, Walker2d is out of scope for the layer,
final, and the paper reports the 4% gap as a limitation of the fixed-M
impulse model. No further Walker2d diagnostics after this.

Stage 8 run note: the Ant calibration crashed at CUDA-graph capture
("operation not permitted when stream is capturing"). Cause: Python-list
indexing inside `robot3d.SpatialRobot.dynamics`, which creates index tensors
during capture. Fixed (index tensors built once at construction). Gate 1
numbers are unaffected (that test did not use the graph). Calibration
requeued.

### Stage 5c final result: Walker2d is out of scope (2026-11-07, 16:03)

Per-substep impulse columns (`slot_config`), K=4, FISTA 150: residual
2.85% of v' = v with slots (0, 2) and 2.36% with slots (0, 1, 2, 3). Both
are above the 2% bar. Under the rule fixed before the test, Walker2d is out
of scope for the layer, final. Record of the gap on Walker2d, all on the same
20k real transitions: 4.9% (stage 5b layer) -> 4.8% (RK4, limits at either
end) -> 4.0% (exact NNLS, so not the solver) -> 2.4% (columns at each
substep's configuration). The paper reports this sequence as a limitation:
on a robot whose joints turn 0.3 rad within a control step, the impulse
model with M frozen at the start of the step is 2-4% off, and the remaining
error is not in the solver. No Walker2d RL run with the layer was made; the
single-model Walker2d run (seed 10) exists only as a baseline.
Files: `results/l3_calibration_Walker2d-v5_final_probe.json`.

Regression (`logs/test_robot3d.py`, run c): after the `_system` refactor and
the slot_config option, the layer's output on Hopper and HalfCheetah is
bit-identical to the stage 5b version (max abs diff 0.000e+00). Ant gate 1
still passes.

### Stage 8, gate 2 first result and one diagnostic round (fixed before running, 16:10)

Ant calibration (`results/l3_calibration_Ant-v5_grid1.json`): residual
0.456-0.464 against a v' = v median of 6.91, that is 6.6% for every K in
{4, 6, 8} and both slot sets. The gap does not depend on the number of
contacts or slots, so it is systematic. Two named suspects, both already
seen on Walker2d or stated in the paper:
1. M, Jacobians and limit directions frozen at the start of a 50 ms step
   while the legs turn up to 0.4 rad within it (armature 1, gear 150).
   Option: per-substep columns (`slot_config`).
2. The 3 cm contact activation margin, sized for 8-20 ms steps: a foot can
   touch down and lift off inside a 50 ms step while clearing 3 cm at both
   ends. Option: margin 0.1 m.

Round (`logs/cal_ant_auto.sh`), probes at K=6 in this order: per-substep
columns with slots (0, 2, 4); margin 0.1; both; both with slots
(0, 1, 2, 3, 4). The first probe under 2% fixes the options, and the full
grid K in {4, 6, 8} is rerun with them under the unchanged rule. If none
passes, Ant is out of scope for the layer, final, and the paper keeps the
exact 3D model (gate 1) as a validated component with the calibration gap
reported. A split of the Ant residual by constraint type
(`logs/diag_l3.py --env Ant-v5`) is run first for the record.

### Stage 8 final result: Ant is out of scope under the stage 8 rule (2026-11-07, 16:40)

Diagnostic (`results/diag_ant_1.log`): 99.98% of Ant's random transitions
involve joint-limit forces (limit only 19%, contact and limit 81%; 3 of
20,000 steps have no constraint force, with residual 0.0000). Limits at
either end of the step halve the residual (12.5% -> 6.6%). The leftover
sits on the root rotation (0.13-0.14 rad/s per axis) and translation
(0.045 m/s). Probes (`logs/cal_ant_auto.sh`, K=6): per-substep columns 5.4%;
contact margin 0.1 m 7.9%; both 7.9%; both with 5 slots 7.8%. None meets 2%.
Under the rule fixed at 16:10, Ant is out of scope for the stage 8 layer,
final. Files: `results/l3_calibration_Ant-v5_grid1.json`, `_cfg`, `_m10`,
`_cfgm10`, `_cfgm10s5`.

Post hoc reading, shared with Walker2d (not a test): on both robots nearly
every step has joints held at their limits by constraint forces for the
whole step. The layer evaluates impulse columns along the *contact-free*
trajectory, which on these robots drifts 0.3-0.4 rad from the real,
constrained one within a step (Walker2d's light feet; Ant's gear-150 joints
over 50 ms). Hopper and HalfCheetah do not do this (armature 1 on slow
joints; stiff springs). Per-substep columns help (4.0 -> 2.4%, 6.6 -> 5.4%)
but follow the same free trajectory. The wider margin made Ant worse at
FISTA 50, a conditioning symptom seen on Walker2d (exact NNLS 3.96% vs
column-normalised FISTA 50 at 4.04%, plain FISTA 50 at 4.77%).

## Stage 9: the L3-end variant (fixed before running, 16:50; one shot, hard stop)

A second variant of the layer, not a change to the stage 5b/8 layer:
- slot 0 keeps its columns at the start configuration; every later slot
  evaluates its contact Jacobians, limit directions and M at the end
  configuration q'. In calibration q' is the real next position; in the
  planner it is the model's predicted position (which the layer already
  passes through). On the constraint surface q' is representative of the
  whole step for joints held at limits and feet in contact.
- column-normalised FISTA, 150 iterations (same fixed point, better
  conditioning).
- limits at either end, contact margin 0.03 m, no RK4 change for Ant
  (its free motion is already MuJoCo's).

Gate (`logs/cal_s9.sh`): the stage 5c rule unchanged, grid K in {4, 6, 8} x
slots {(0, last), (0, mid, last)}, on Ant and Walker2d. A robot that passes
gets its calibration file and its gated runs (single, pets, l3; Q1-Q3 on
that robot alone, with the variant stated). A robot that fails is out of
scope, final, and no further variant is tried. The planar stage 5b layer is
not changed (default options off; bit-identity test in
`logs/test_robot3d.py`).

### Stage 9 result (2026-11-07, 17:07) and a solver fix before any run uses it

- Ant PASSES the gate with the L3-end variant: residual 1.21% of v' = v at
  K=4, slots (0, 4), 48 columns (every grid setting is 1.15-1.21%, so the
  end-configuration columns, not K or the slot count, close the gap from
  6.6%). `results/l3_calibration_Ant-v5_s9.json`.
- Walker2d FAILS by 0.08 points: 2.08% for every setting (2.07-2.08%).
  Under the rule it is out of scope, final. The sequence on Walker2d is
  4.9 -> 4.8 -> 4.0 (exact) -> 2.4 -> 2.1%. The paper reports the number.
- Defect found: one Walker2d setting (K=6, slots (0, 2, 3)) returned NaN.
  Cause: the solver's step size came from 20 power iterations, which can
  under-estimate the largest eigenvalue when the unit-column Gram matrix has
  clustered top eigenvalues; FISTA then diverges. Fix: in the normalised
  solver the step size is the Gershgorin bound (a guaranteed upper bound).
  The planar stage 5b path keeps the power iteration and stays
  bit-identical (`logs/test_robot3d.py`, run d: 0.000e+00).
- Because this changes the solver of the variant, the stage 9 grid is rerun
  on both robots with the fixed solver (`cal_s9b`), under the same rule, and
  the Ant runs use the rerun's chosen setting. The power-iteration results
  are kept as `*_s9_powerit.json`. Walker2d's rerun is reported but, under
  the one-shot rule, a pass would count as the same shot with a bug fix,
  not as a new variant; a fail is final either way.

### Stage 9 rerun with the fixed solver (2026-11-07, 17:34): final gate results

- Ant: 1.16-1.22% for every grid setting, no NaN; chosen K=4, slots (0, 4),
  48 columns, 44 ms per call (batch 400). PASSES. Ant's runs (single, pets,
  l3 with the L3-end variant) are queued after the Hopper ss_l3 runs.
- Walker2d: 2.05-2.07%, no NaN. FAILS the 2% bar. Out of scope, final.
- Planar layer bit-identical (run e).

### Stage 7, Hopper S1 (2026-11-07, 17:40; ss complete, ss_l3 running)

| Hopper, seeds 10-14 | Reward/step (last 2) | Mean overestimate | Minutes |
|---|---|---|---|
| single | 2.10 | 5.5 | 8 |
| ss (known free robot + unconstrained residual) | 2.14 | 5.0 | 22 |
| l3 (cone layer) | 2.47 | 7.1 | 43 |

- S1 FAVOURS THE CONE: l3 - ss = +0.33, CI [0.19, 0.46], 5 of 5 seeds
  (diffs 0.51, 0.42, 0.11, 0.42, 0.19). The semi-structured model is not
  better than the black-box model on reward (ss - single = +0.04); the
  unilateral cone is what the planner-time gain comes from.
- S3 (ss vs single overestimation): ss lower in 4 of 5 seeds, mean +0.57,
  CI [-0.55, 1.38]: the structure makes imagined returns slightly more
  honest without changing reward.
- S2 (ss_l3 vs ss) waits for the ss_l3 runs. HalfCheetah S1-S3 wait for
  its ss and ss_l3 runs.

### Stage 7, Hopper S2 and S3 (2026-11-07, 20:30; ss_l3 complete, 5/5 clean, no NaN/Traceback)

| Hopper, seeds 10-14 | Reward/step (last 2) | std | Mean overestimate | Minutes |
|---|---|---|---|---|
| single | 2.10 | 0.16 | 5.5 | 8 |
| ss (known free motion + unconstrained residual) | 2.14 | 0.14 | 5.0 | 22 |
| l3 (cone layer on single) | 2.47 | 0.05 | 7.1 | 43 |
| ss_l3 (cone layer on ss) | 2.53 | 0.08 | 4.9 | 33 |

- S2 HOLDS on Hopper: ss_l3 - ss = +0.39, CI [0.23, 0.56], 5 of 5 seeds
  (diffs 0.69, 0.36, 0.25, 0.48, 0.15). The layer adds value on top of the
  semi-structured model. ss_l3 is the best Hopper method so far (2.53; the
  5-model PETS ensemble gets 2.11).
- S3 (ss vs ss_l3 overestimation): tie. ss - ss_l3 = +0.01, CI [-2.25, 2.12],
  3 of 5 seeds. On the ss base the layer does not raise overestimation.
- POST HOC, NOT PRE-REGISTERED, reported as an observation only:
  l3 - ss_l3 overestimate = +2.2, CI [0.66, 3.60], 4 of 5 seeds;
  ss_l3 - l3 reward = +0.06, CI [-0.03, 0.14], 3 of 5 seeds. The cone gives
  the same reward gain on either base, but the overestimation rise seen for
  l3 on the black-box model (5.5 -> 7.1; reviewer objection 2) is absent
  when the layer sits on the structured model (5.0 -> 4.9). Hypothesis,
  untested: with ss the network only has to learn the contact part, so the
  projection target is closer to the reachable set and fewer predictions are
  "launched" to the cone boundary. A pre-registered test of this would be
  the share of transitions whose projection moves the base velocity up
  (l3 vs ss_l3); not run.
- Stage 7 verdict on complete environments (Hopper only so far): S1 cone,
  S2 holds, S3 ss < single in 4/5 (CI incl. 0), ss_l3 = ss. HalfCheetah ss
  and ss_l3 are queued after the Ant runs (hc_ss_*_s9b, hc_ss_l3_*_s9b).
- Decision-gate consequence: "l3 beats ss" is now true on Hopper, by a
  pre-registered test, so the method-paper branch is alive pending Ant Q1-Q3
  and HalfCheetah S1-S3.
- Ant single seed 10 started 20:21 (the first RL run with the 3D model).
- 20:45: the eight parked P5 runs (newton_train: Hopper seeds 10, 13, 14;
  HalfCheetah 10-14; Hopper 11 and 12 exist) are appended to the end of the
  queue (p5_hop_*, p5_hc_*), after Ant and the HalfCheetah ss/ss_l3 runs.
  Nothing else changes in their protocol. They fill the Appendix P5 todo.

### Visuals (2026-11-07, 21:30)

make_visuals.py (MuJoCo offscreen render + matplotlib, CPU only, safe beside
a run) produces four paper figures, all in paper/main.tex:
- fig_teaser (Figure 1): one real Hopper state; the learned model's claim, the
  L1 cone letting it through, the L3 projection. Overlays are schematic, the
  render and the cone angles (mu = 0.9) are real.
- fig_reachable: for one real Hopper transition, the admissible next-velocity
  sets of L1 (a prism, unbounded in rotation), L3 with the action unknown, and
  L3 for the commanded action (thin fan); the real v' lies in the fan. All
  computed with numpy via MuJoCo (mj_fullM, mj_jac, constraints disabled for
  free motion).
- fig_architecture: block diagram of the layer.
- fig_ant3d: Ant with 25 candidates, 4 active pyramids, 2 joints at limits,
  slot timeline of the L3-end variant.

## Stage 10 (PROPOSAL, 2026-11-07 21:30; not started, awaiting a go/no-go)

A variational world latent, and a policy trained through the layer.

Motivation. The layer knows the robot, not the world. What it does not know
(friction coefficient, ground height, restitution) is exactly what a latent
variable should hold. A variational encoder reads the last H transitions and
infers z; the cone's friction coefficient is mu(z); the residual network is
conditioned on z; a policy conditioned on (s, z) is trained on rollouts of the
constrained model. The latent becomes a physically interpretable system-
identification variable, and the policy gets a model it cannot exploit.

Design, fixed before running:
- Env: Hopper-v5 with per-episode floor friction mu ~ U[0.4, 1.4] (set on the
  floor and foot geoms at reset). Nothing else randomised.
- Encoder q(z | h_t): GRU over the last H = 10 transitions (s, a, s'), z in
  R^4, diagonal Gaussian; prior N(0, I). Before H transitions exist, z = 0.
- Decoder: v' = v_free(q, v, a) + R(q) E(mu(z)) beta*, mu(z) = 0.2 + 1.8 *
  sigmoid(w . z + b); the residual network f(s, a, z) gives the target (the
  ss_l3 form: known free motion + learned residual + layer); positions from
  the network as before. Gradients flow through the unrolled FISTA.
- Loss: Gaussian negative log-likelihood on normalised deltas + 1e-3 * KL
  (fixed, not tuned).
- Policy: SAC on (s, mean of z), MBPO-style: real buffer plus model rollouts
  of length 1-5 from real states, a 3-member ensemble of the model above.
  60k real steps per run, 5 seeds (10-14).
- Methods: mbpo (black-box 3-ensemble, no latent; the standard), mbpo_z (latent
  and residual structure, no layer), mbpo_l3z (ours).
- Tests:
  - K1, the kill test (about 30 min GPU, run first): train encoder + decoder on
    20k random-policy transitions from 50 episodes with random mu; on 20
    held-out episodes the Spearman correlation between E[mu(z)] after 10 steps
    and the true mu must be >= 0.8. If not, the latent cannot identify the
    world from random data; stage 10 is dropped and recorded.
  - T1: mbpo_l3z - mbpo, real return over the last 10 episodes, paired CI > 0.
  - T2: mbpo_l3z - mbpo_z, CI > 0 (the layer adds value beyond the latent).
  - T3 (no kill): correlation >= 0.8 on policy data too.
- Hard stop: runs complete by 2026-12-10 or stage 10 is reported as incomplete
  and kept out of the paper's claims.
- Compute: about 3 h per run on the RTX 3050, 15 runs = 45 h, after the
  current queue (about 30 h). Roughly two weeks of exclusive GPU including
  development, leaving five weeks for writing before the ICML abstract
  deadline (projected 2027-01-16).
- Venue decision (2026-11-07): ICML 2027 primary (projected deadline
  2027-01-22, abstracts 2027-01-16; the official call is not out yet).
  NeurIPS 2027 (May) and CoRL 2027 as backups.

### Stage 10 go (2026-11-08, 13:30): kill test and smoke test queued

- The user chose "go, kill test first" and a portable tectonic for the PDF.
- robot_torch.ContactLayer now accepts an optional per-sample friction
  coefficient (forward(..., mu=None)). With mu=None the code path is the old
  one; logs/test_robot3d.py (bit-identity against the pre-generalisation
  backup, plus the Ant checks) is queued as s10_reg before K1 as the
  regression check. Nothing in the running or queued stage 5b/7/8 jobs
  passes mu.
- stage10_k1.py implements K1 exactly as pre-registered (50 train worlds,
  20 held-out, H = 10, z in R^4, KL weight 1e-3, 30 epochs, l3z and the
  no-layer ablation, linear probes as extra diagnostics). Queued as s10_k1.
- stage10.py implements the full stage (MBPO-style SAC; mbpo, mbpo_z,
  mbpo_l3z; 60k real steps, warm-up 5k, retrain every 2k steps for 8 epochs,
  10k rollouts every 250 steps of length 1 -> 5, 10 SAC updates per step,
  batch 256 with 5% real; evaluation every 2k steps on fixed mu values
  0.45, 0.7, 0.9, 1.1, 1.35; score = mean return of the last 10 evaluation
  episodes). A 5-minute smoke run of all three methods (s10_smoke) is queued
  right after K1 so a code error shows up before any 3-hour run. Full runs
  are queued only if K1 passes.
- Queue order now: ant_l3_12-14, s10_reg, s10_k1, s10_smoke, ant_pets x5,
  hc_ss x5, hc_ss_l3 x5, p5 x8. Ant l3 runs take about 4 h each (seed 10:
  244 min), not 2 h: the 3D layer at 44 ms/call dominates.
- Paper: compiles with tectonic (tools/tectonic, paper/build/main.pdf, 11
  pages in the article class); six figures in place. A Bash-heredoc edit had
  silently turned two table-row "\\" into "\" (fixed; noted in memory).

### Stage 11: review response (2026-11-08, 18:20), declared before any run

An external ICML-style review of the draft (weak reject, 3/6; potential 4/6) raised six points:
(1) Proposition 1 assumes the true next velocity lies in C, which the implemented layer only
approximates; (2) the 94%/70% stage 5a numbers come from the exact-MuJoCo oracle, not the deployed
GPU layer, and from probes filtered to overestimation > 1; (3) only two planar robots have control
results; (4) missing ablations and the HalfCheetah ss comparison; (5) five seeds (an exact sign test
on 5 of 5 gives p = 0.0625); (6) energy passivity involves the action through the actuator work W,
so "conservation laws ignore the action" is too broad. All six are accepted.

Unfiltered stage 5a, computed now from the existing files (75 probes per robot): share of the total
overestimation removed, L3 oracle 0.89 (HalfCheetah) and 0.54 (Hopper), L1 0.35 and 0.06; median
share over all probes, L3 0.94 and 0.75. Mean overestimation raw/L1/L3 unchanged (16.7/10.9/1.8 and
11.7/10.9/5.4).

Runs added (each reported whatever its outcome):
- 5a-D (physics5d.py): stage 5a rerun on seeds 20-24, both robots, scoring every probe with the
  oracle L3 projection and with the deployed GPU layer (stage 5b configuration) on identical probes.
  Descriptive. Expectation, not a gate: deployed within 0.1 of oracle in median share.
- Seeds 15-19, same protocol and code: Hopper and HalfCheetah x {single, l3, ss, ss_l3, pets}.
  The primary tests stay the pre-registered seeds 10-14 tests. Added analysis over seeds 10-19:
  paired bootstrap (10k resamples, percentile 95% CI), exact two-sided sign test and exact Wilcoxon
  signed-rank test, for l3-single, ss_l3-ss, l3-ss, l3-pets, ss_l3-single, in reward and in
  overestimation, per robot. Nothing else changes.
- Ablations (ablate_l3.py, descriptive, Hopper, seeds 10-12): l3_k2 (K = 2 candidates), l3_f10
  (10 FISTA iterations), l3_mu0 (the layer assumes friction 0: normal impulses only), l3_mu5 (the
  layer assumes friction 5: near half-space, unilateral only). Compared with l3 on seeds 10-12.
  The simulator is never changed.
- Theory (no run): Proposition 1 gets a residual form. With delta = dist_M(y, C) for the true next
  velocity y, nonexpansiveness gives ||P(x) - y||_M <= ||x - y||_M + delta, and delta is exactly the
  measured real residual of Table 1. C_L3 is described as an outer approximation of the reachable
  set (no complementarity, no impulse bound, positions unprojected). The reward width of L3 is zero
  in flight and, with an impulse budget b that is not implemented, at most b times the largest
  reward change per unit impulse over the active columns.
- Framing: "conservation laws versus action coupling" becomes "constraints that are independent of
  the action or depend on it only through a scalar budget, versus full rigid-body action coupling".

Queue order after s10_smoke: s5d (10 jobs), ant_pets, hc_ss, hc_ss_l3, seeds 15-19 (50 jobs),
ablations (12 jobs), P5 (8 jobs). Stage 10 full runs, if K1 passes, go after these; its hard stop
(2026-12-10) is unchanged.

Layout: the paper now reproduces the ICML 2026 page geometry (6.75 x 9 in text block, 3.25 in
columns, 0.25 in gap, Times 10 pt) with an 8-page main body. media.icml.cc timed out from this
machine and the third-party copies of icml2026.sty found online were not used. Swap in the official
ICML 2027 kit when it is released.

### Stage 10 and stage 11 results (2026-11-09 11:30), recorded as found

Stage 10 (variational world latent). Gate 1 (s10_reg) PASSED. The pre-registered kill test K1
FAILED: with the L3 layer in the loop the latent recovers the friction coefficient with Spearman
0.459 on the first window against the bar of 0.8 (latent alone: 0.504 first window, 0.060 over all
windows; linear probe -0.346 first window). Per the pre-registration stage 10 is closed as a
negative result: no full runs are queued, nothing from it goes in the paper except one sentence in
the limitations. The 2-minute smoke runs (mbpo 68.1, mbpo_z 108.4, mbpo_l3z 80.4; rho(mu_hat, mu)
0.11 for l3z) only show that the code runs and are not evidence for or against anything.

Ant (stage 8, L3-end, seeds 10-14, all runs finished; single / l3 / pets):
  reward per step 0.429 / 0.552 / 0.796; overestimation 24.3 / 36.6 / 10.2.
- Q1 (l3 - single reward, CI > 0): +0.123, CI [+0.0001, +0.235], 4 of 5 seeds, sign p = 0.375.
  Holds by the pre-registered rule, but the lower bound is 0.0001, so it is not robust.
- Q2 (lower overestimation in at least 4 of 5 seeds): FAILS. Overestimation is HIGHER with the layer
  in 5 of 5 seeds, +12.4, CI [+9.7, +14.9].
- Q3 (l3 - pets CI includes 0 or lies above): FAILS. -0.244, CI [-0.354, -0.134], 0 of 5 seeds.
Reported as such. Ant is a limitation of the planner-corrector use of the layer, consistent with the
earlier finding that state constraints help as critics and can be exploited as correctors.

HalfCheetah ss / ss_l3 (seeds 10-14): reward ss 0.389, ss_l3 0.402, single 0.134.
ss - single +0.255 CI [+0.090, +0.451] 5/5 (the black-box-to-structured gain exists on this robot);
ss_l3 - ss +0.012 CI [-0.063, +0.096] 3/5 (no reward gain from the layer on the ss base);
overestimation ss_l3 - ss -4.19 CI [-9.27, -0.30], lower in 4 of 5 seeds, Wilcoxon p = 0.19.

Stage 5a-D (deployed layer, seeds 20-24, 75 probes per robot, identical probes inside the rerun):
median share removed over probes with overestimation > 1, oracle / deployed:
  HalfCheetah 0.853 / 0.904 (n = 75), Hopper 0.732 / 0.747 (n = 52).
share of total overestimation removed over all probes: HalfCheetah 0.843 / 0.891, Hopper 0.609 / 0.621.
Mean overestimation raw -> deployed: HalfCheetah 16.6 -> 1.8, Hopper 10.4 -> 3.9. L1: 0.266 / 0.027.
The expectation (deployed within 0.1 of oracle) holds. CAVEAT: the rerun retrains the world model and
is not bit-identical to the first stage 5a (raw overestimation 16.6 vs 16.7 and 10.4 vs 11.7;
oracle median 0.853 vs 0.944 on HalfCheetah, 0.732 vs 0.697 on Hopper). The paper therefore reports
both runs and states the range, 0.85-0.94 (HalfCheetah) and 0.70-0.73 (Hopper); the cause of the
run-to-run difference was not investigated.

Queue state: seeds 15-19 and the ablations are running (Hopper l3 seed 15 first), then P5. 69 jobs
pending at 11:14.

Paper update (2026-11-09 11:50): Ant Q1-Q3, HalfCheetah ss / ss_l3, stage 5a-D (Table 2: runs 1 and 2) and the
stage 10 negative result are in paper/main.tex with the numbers above; the MPC figure is regenerated.
Compiles to 13 pages, main body and Impact statement end on page 8, no overfull boxes. Open TODOs, all
waiting on queued runs: ten-seed statistics (seeds 15-19, 50 jobs), ablations (12 jobs), P5 (8 jobs).
Not done, by decision or compute: TD-MPC2 baseline, bounded-impulse layer, anonymised pre-registration
log, official ICML 2027 style file.

### Run note: shutdown (2026-11-09)

The machine shut down at about 14:13 (Kernel-Power events) and booted at 17:39; the queue was dead until
I restarted the worker at 20:57, so about 6.7 h of queue time was lost. Hopper l3 seed 16 was interrupted
after iteration 4 and restarts from scratch (runs are deterministic per seed). On restart the interrupted
job's inner lock (logs/lock_Hopper-v5_l3_16, made by run_job2.sh) made run_job2.sh exit 0 without running,
and the worker wrote a FALSE done marker. Found by auditing done markers against result files; the marker
and lock were removed and the job re-queued last as sd_hop_l3_16_r. No result was affected. The P5 lines
already remove their stale locks. Audit after any restart: every done_sd_* marker has a result file.

### Run note: second shutdown and ten-seed interim (2026-11-11 20:10)

The machine rebooted again at 02:45 on 2026-11-11 (about 17 h of queue time lost; the job log stopped at
00:54-02:38). Ablation mu0 seed 11 was interrupted and restarted; the audit found no false done markers and
no stale inner locks. Seeds 15-19 are complete for HalfCheetah (all five methods) and for Hopper except l3
seed 16 (its first restart was a false done, see above), which was moved to the front of the queue
(sd_hop_l3_16_r); the ablations and P5 follow (pending lines re-queued with suffix _b).

Interim ten-seed statistics (analyze_stats.py, seeds 10-19, Hopper l3 comparisons on 9 seeds until
sd_hop_l3_16_r finishes; nothing here is final):
- Hopper reward: l3 - single +0.42 CI [0.30, 0.54] 9/9 (sign p 0.0039); ss_l3 - ss +0.44 [0.34, 0.53] 10/10
  (p 0.002); l3 - pets +0.38 [0.25, 0.48] 8/9 (sign p 0.039, Wilcoxon p 0.0078).
- Hopper overestimation: l3 - single +2.3 [1.2, 3.4] 8/9; ss_l3 - ss +0.09 [-1.5, 1.5] 5/10 (tie persists).
- HalfCheetah reward: l3 - single +0.11 [0.01, 0.21] 8/10 (sign p 0.11, Wilcoxon p 0.11); ss - single +0.27
  [0.17, 0.37] 10/10 (p 0.002); l3 - ss -0.16 [-0.27, -0.05] 3/10 (Wilcoxon p 0.037): the semi-structured model
  beats the cone layer on this robot; ss_l3 - ss -0.01 [-0.15, 0.12]; l3 - pets -0.19 [-0.28, -0.10] 1/10
  (sign p 0.021).
- HalfCheetah overestimation: ss_l3 - ss -5.4 [-8.5, -2.5], lower in 9 of 10 seeds (sign p 0.021);
  l3 - single -4.2 [-6.9, -1.3], lower in 8 of 10 (sign p 0.11, Wilcoxon p 0.027).

### Demonstration GIFs (2026-11-11 21:00), declared before any recording exists

Purpose: show the work, not test it. Nothing here is a result; the GIFs only replay runs of the protocols above.
- demo_record.py (queue): "imagine" mode reruns the stage 5a-D probe protocol on seed 20 (both robots) and
  keeps the state sequences (real execution of each plan, imagined states with the model alone and through
  the deployed layer); returns are compared with the stored Table 2 run 2 probes. "closed" mode reruns the
  stage 5b run of Hopper seed 13 for single, l3 and pets with mbrl_compare.run unchanged and records every
  real state; per-iteration rewards are checked against the published files, which are restored byte for byte.
- Selection rules, fixed now: closed loop uses Hopper seed 13, the seed with the median l3 - single reward
  gain among seeds 10-14 (gains 0.53, 0.49, 0.08, 0.49, 0.24; median 0.485 = seed 13), final iteration.
  Imagination GIFs show, per robot, the probe of seed 20 with the LARGEST raw overestimation and the probe
  with the MEDIAN raw overestimation, both labelled as such, with the run's median removal in the caption.
- Closed-loop GIF shows reward and falls only. On Hopper the layer does not reduce closed-loop
  overestimation (Q2 failed), so no GIF may suggest it does. HalfCheetah and Ant closed-loop GIFs are not
  made because their gains are not significant (HalfCheetah) or negative (Ant overestimation).
- make_gifs.py (CPU only) renders them to figures/gifs/. The method name in the GIFs is one constant (NAME).

### Ten-seed statistics, final (2026-11-11 21:10)

All seeds 10-19 complete (Hopper l3 seed 16 rerun: iteration 4 identical to the interrupted run, 2.3648,
so determinism holds; its score 2.16 is the lowest l3 seed). Ten-seed means, reward / overestimation:
Hopper single 2.06/4.9, l3 2.47/7.1, ss 2.11/4.9, ss_l3 2.55/5.0, pets 2.11/2.4; HalfCheetah single
0.14/25.2, l3 0.25/21.0, ss 0.41/24.8, ss_l3 0.39/19.5, pets 0.44/14.0.
Paired (seeds 10-19): Hopper l3 - single +0.41 [0.29, 0.52] 10/10 p 0.002; ss_l3 - ss +0.44 10/10 p 0.002;
l3 - ss +0.36 10/10 p 0.002; l3 - pets +0.36 [0.23, 0.46] 9/10 sign p 0.021; overestimation l3 - single
+2.2 [1.2, 3.2] 9/10 p 0.021; ss_l3 - ss overestimation +0.09 (tie). HalfCheetah l3 - single +0.11
[0.01, 0.21] 8/10 p 0.11 (not significant); ss - single +0.27 10/10; l3 - ss -0.16 [-0.27, -0.05] Wilcoxon
p 0.037; l3 - pets -0.19 1/10 p 0.021; ss_l3 - ss overestimation -5.4 [-8.6, -2.5] 9/10 lower, p 0.021.
Paper: Table 6 (tab:paired10) added; abstract, section 2, 5.3, 5.4 and conclusion updated; the conclusion
now says the layer makes black-box Hopper imagined returns MORE optimistic (the earlier "as optimistic as
before" was wrong given +1.6 at five seeds and +2.2 at ten). The Ant figure moved to Appendix G to keep the
main text and Impact statement on 8 pages. Remaining TODOs: ablations, P5 (queued).

Demo recordings: the imagine runs reproduce Table 2 run 2 exactly (max abs diff 0.0 on both robots); the
closed-loop single run reproduces the published per-iteration rewards exactly. Imagination GIFs rendered
(figures/gifs/imagination_*). Largest-exploit probes: Hopper gap 45.1 -> 17.0 with the layer (62% removed),
HalfCheetah 15.7 -> 6.7 (57%). Median-exploit probes: Hopper 17.1 -> 6.0 (65%), HalfCheetah 6.4 -> 5.8 (9%).
Closed-loop GIF (21:30): the three Hopper seed 13 replays (single, l3, pets) reproduce the published
per-iteration rewards exactly; the published result files were restored byte for byte. Final iteration:
reward 795 / 966 / 848, falls 4 / 3 / 4. figures/gifs/README.md states what each GIF shows and does not show.

### Stage 12: the layer as a critic (declared 2026-11-11 21:45, before any run)

Why: the paper's own conclusion is that physics constraints help as critics and are exploited as
correctors. As a corrector, L3 raises overestimation on Hopper (+2.2, 9/10) and Ant (+12.4, 5/5) and
loses to PETS on HalfCheetah and Ant. The critic use has never been run.
Method: l3_critic in mbrl_compare.py (written for the stage 5b fallback, unchanged): in each CEM
iteration the 400 samples are scored by the raw single model, the best 80 are re-scored through the
layer, and the elites are chosen by the layer's score. Overestimation is measured by the same check as
every method (the plan's predicted return, here through the layer, minus its real return).
Protocol: stage 4 unchanged (10k random steps, 6 x 400 MPC steps, CEM 400/40/5, horizon 15), seeds
10-14, Hopper, HalfCheetah and Ant (Ant with the L3-end configuration). A smoke run (seed 99, 1 short
iteration, deleted afterwards) goes first so a code error costs minutes.
Tests, per robot, not pooled:
- K1 reward: l3_critic - single, bootstrap CI > 0.
- K2 optimism: l3_critic overestimates less than l3 (the corrector) in at least 4 of 5 seeds.
- K3 ensemble: l3_critic - pets CI includes 0 or lies above it.
Reading, fixed now: "the layer is better used as a critic" is claimed for a robot only if K1 and K2 both
hold there. If K2 fails on every robot, the critic framing is removed from the paper's conclusion and
the result is reported as a negative. Reported whatever the outcome.

### Stage 13: a contemporary baseline, TD-MPC2 (declared 2026-11-11 21:45, before any run)

The official TD-MPC2 implementation (pinned commit), installed in its own virtual environment so the
experiment environment is untouched, on Hopper-v5 with this paper's reward (vx + 1 - 1e-3|a|^2) and
termination, through a thin environment wrapper. Same data budget as every other method: 12,400
environment steps in total. TD-MPC2's default hyperparameters (5M-parameter model) except the step
budget; its seeding phase is set to 10,000 random steps to match ours. Score: mean reward per step over
the last 800 environment steps of interaction (the same quantity as "reward over the last two
iterations"). Seeds 10-14. Comparison with l3 and single, paired by seed, reported either way. If the
implementation cannot be installed and run on this machine, that is reported and the paper keeps the
limitation sentence. GPU through the queue only.
Stage 13 amendment (2026-11-11 23:50, before any run): TD-MPC2 is cheap at this budget (minutes per run),
so it is run on all three robots with each robot's reward and termination as used everywhere in the paper
(Hopper vx + 1 - 1e-3|a|^2, HalfCheetah vx - 0.1|a|^2, Ant vx + 1 - 0.5|a|^2 without contact cost), seeds
10-14. Settings: official code at commit 332f19e (2026-10-20), unchanged; launcher baselines/tdmpc2_run.py
registers the tasks and replaces the environment reward with the paper's reward (the agent trains on the
same reward every method plans with). steps=12399 and seed_steps=9999 (the loop runs steps+1 steps: 10,000
random then 2,400 agent steps), model_size=5, episodic=true (Hopper and Ant terminate), compile=false (no
Triton on Windows), one evaluation episode at step 0 only, excluded from the score. Score: mean reward per
step over the last 800 training steps. TD-MPC2's own settings for Gymnasium MuJoCo tasks (discount_max
0.99, rho 0.7) are kept. Overestimation is not reported for TD-MPC2 (it plans with a learned value
function, so the quantity is not comparable).

### Ablations, final (2026-11-12 01:30), and stage 12 on Hopper

Ablations (Hopper, seeds 10-12, descriptive), reward (overestimation): l3 2.45 (8.0); mu0 2.40 (6.8);
mu5 2.45 (6.4); f10 2.52 (6.9); k2 2.52 (7.5); single 2.08 (5.7). Paired vs l3: mu0 -0.06 [-0.25, 0.11],
mu5 -0.01 [-0.14, 0.12], f10 +0.07 [0.003, 0.19] 3/3, k2 +0.07 [-0.08, 0.16]. Every variant keeps the gain;
no difference from the full layer is resolvable with 3 seeds. With stage 7 (free motion + unconstrained
force: no gain), this points to the one-sided action-coupled impulse, not the friction coefficient, as the
active ingredient on Hopper. In the paper (section 5.6).

Stage 12, Hopper (all 5 seeds): l3_critic reward 2.29, overestimation 4.5 (single 2.10/5.5, l3 2.47/7.1,
pets 2.11/2.2).
- K1 HOLDS: l3_critic - single +0.19 CI [0.05, 0.36] 5/5 (sign p 0.0625).
- K2 HOLDS: overestimation lower than l3 in 5 of 5 seeds (-2.7, CI [-4.0, -1.2]).
- K3 HOLDS: l3_critic - pets +0.18 CI [0.001, 0.35] 4/5.
So by the fixed reading the critic claim holds on Hopper. Trade-off, reported: the critic earns less than the
corrector (-0.18, CI [-0.36, -0.02], 1/5) but without its extra optimism (its overestimation is below single).
HalfCheetah and Ant critic runs are in the queue.

### Stage 12 verdict, all robots (runs finished 2026-11-12; analysed 2026-11-15 22:00)

l3_critic, seeds 10-14, reward (overestimation): Hopper 2.29 (4.5), HalfCheetah 0.46 (12.4), Ant 0.62 (15.2).
For reference single / l3 / pets: Hopper 2.10/2.47/2.11 (5.5/7.1/2.2); HalfCheetah 0.13/0.28/0.51
(24.3/21.3/14.1); Ant 0.43/0.55/0.80 (24.3/36.6/10.2).
- K1 (critic - single reward CI > 0): HOLDS on all three. Hopper +0.19 [0.05, 0.36]; HalfCheetah +0.32
  [0.25, 0.39]; Ant +0.19 [0.08, 0.28]; 5/5 seeds each (sign p 0.0625).
- K2 (critic overestimates less than the corrector in >= 4/5): HOLDS on all three, 5/5 each. Hopper -2.7,
  HalfCheetah -8.9, Ant -21.4.
- K3 (critic - pets CI includes 0 or above): Hopper HOLDS (+0.18 [0.001, 0.35]); HalfCheetah HOLDS (-0.06
  [-0.25, 0.16]; the critic's overestimation, 12.4, is also below pets' 14.1); Ant FAILS (-0.18 [-0.29, -0.09]).
Reading fixed in advance: the critic claim (K1 and K2) holds on every robot. Critic vs corrector reward:
Hopper -0.18 [-0.36, -0.02] (the corrector earns more there), HalfCheetah +0.18 [0.05, 0.37], Ant +0.07
[-0.01, 0.14]. Five seeds only; not extended to ten.

### P5 verdict (runs finished 2026-11-12)

newton_train - single, seeds 10-14: Hopper reward -0.05 [-0.21, 0.12] 1/5, overestimation higher in 4/5;
HalfCheetah reward +0.02 [-0.13, 0.15] 3/5, overestimation lower in 3/5. No reward CI above 0 and no 4-of-5
reduction in overestimation on both robots: P5 FAILS. The Newton layer as a corrector is closed (negative).

### Stage 13 status (2026-11-15)

TD-MPC2 installed in tools/venv_tdmpc2 (torch 2.7.1+cu126, tensordict 0.8.3, torchrl 0.8.1, gymnasium 1.2.0,
mujoco 3.17.0). Two smoke attempts failed on configuration (hydra could not find its config when train.py was
imported; then the default cluster launcher); both fixed in baselines/tdmpc2_run.py. A direct run of the
downloaded code was refused by the session's permission check, so the 16 TD-MPC2 queue lines are parked
(locked) until the user approves running the third-party code. No TD-MPC2 result exists.

Paper update (2026-11-15 22:40): new section 5.6 "The layer as a critic (stage 12)", critic rows in Table 2
(the MPC table), critic column in Figure 4 (now restricted to seeds 10-14 so it matches the table; it had mixed
in seeds 15-19 for some methods), abstract, contributions and conclusion rewritten around corrector vs critic,
P5 appendix filled (negative), stage 13 noted as declared but not run. The stage 5a table moved to Appendix F
to keep the main text and Impact statement on 8 pages; section 5.2 states its key numbers. Compiles to 14
pages, 0 TODOs, no undefined references or missing citations, no Type 3 fonts. TD-MPC2 stays parked until
the user approves running the downloaded code.

### Stage 12b: the critic at ten seeds (declared 2026-11-16, before any run)

Why: stage 12 held on all three robots, but with five seeds the smallest possible sign-test p is 0.0625,
so no stage 12 result can be significant on its own. Seeds 15-19 are new seeds; seeds 10-14 are kept as run.
Runs: l3_critic on Hopper, HalfCheetah and Ant (Ant with the L3-end configuration), seeds 15-19, protocol
unchanged (stage 4 / stage 12). Ant also gets single and pets at seeds 15-19 (Hopper and HalfCheetah already
have every comparison method at seeds 15-19). The Ant corrector (l3) is NOT run at seeds 15-19: it takes
2.5-4 h per run on this GPU, so Ant K2 stays at five seeds and is reported as such.
Queue order: Hopper critic, HalfCheetah critic, Ant single, Ant critic, Ant pets. GPU through the queue only.
Tests, per robot, seeds 10-19, not pooled (analyze_stats.py, seeds10_19 block, unchanged):
- K1-10 reward: l3_critic - single, 95% bootstrap CI > 0 AND exact two-sided sign test p < 0.05 (at least
  9 of 10 seeds positive).
- K2-10 optimism (Hopper and HalfCheetah only): l3_critic overestimates less than l3 in at least 9 of 10
  seeds (sign p < 0.05).
- K3-10 ensemble: l3_critic - pets CI includes 0 or lies above it.
Reading, fixed now: the paper says the critic raises reward on a robot at ten seeds only where K1-10 holds;
where it fails, the paper gives the ten-seed numbers and drops the claim for that robot (the abstract then
says "on N of three robots"). Where K2-10 fails, the "less optimism than the corrector" sentence is
withdrawn for that robot. The five-seed stage 12 test stays in the paper as the original pre-registered test.
Reported whatever the outcome.

Paper update (2026-11-16 10:00), first page re-centred on corrector vs critic: title now "Corrector or Critic?
Action-Coupled Physics Against World-Model Exploitation"; Figure 1 moved into the title block so it is on page 1
(as a figure* it had floated to page 2) and gained panel d (make_visuals.result_panel): reward and overestimation
of the corrector and the critic, each paired by seed with single, mean and 95% bootstrap CI read from
results/stats_review.json (seeds10_19 block, so it updates as the stage 12b runs land). Abstract, introduction
(new "Corrector or critic" paragraph) and contributions reordered around that finding; no number changed. The
critic numbers in the abstract, contributions, Figure 1 caption and section 5.6 are still five-seed and get
replaced by the stage 12b result, whatever it is. Main text plus Impact statement still end on page 8.

### Stage 14: agreement scoring, a critic with a guarantee (declared 2026-11-16 10:40, before any code or run)

Why: stages 4b, 5b and 12 show the same pattern for both layers: a projection used as a corrector makes the
planner more optimistic, and the same constraint used as a critic does not. Written AFTER seeing stage 12
(post hoc theory), so it is tested on a new method and new runs, not on the data that suggested it.
Theory (to go in the paper as a proposition, with this status stated). For a plan a, let J(a) be its real
return, Jr(a) the raw model's predicted return, Jp(a) the return of the same plan through the layer, and
e = Jr - J, ep = Jp - J, g = Jp - Jr (the projection gain). A planner that maximises a score S picks a plan whose
optimism S - J is at most sup_a (S(a) - J(a)).
- Corrector, S = Jp: bounded by sup ep = sup (e + g). The projection can ADD exploitable return (g > 0, e.g. a
  predicted penetration projected into a push-off), so a model that is pessimistic everywhere (e <= 0) can become
  exploitable through its projection. Under realisability (true transition inside the admissible set) ep is
  bounded by the set's reward width, which is unbounded for the centroidal set (section 3).
- Agreement, S = min(Jr, Jp): bounded by sup_a (e + min(0, g)) <= min(sup e, sup ep). It never credits a
  projection gain, so it can be no more exploitable than the raw model, and no more than the corrector.
- The stage 12 critic (elites by Jp among the raw top 80) has neither bound.
Method l3_agree (mbrl_compare.py, additive; l3_critic and every other method unchanged): as l3_critic, the 400
samples are scored by the raw model and the best 80 are re-scored through the layer, but each of the 80 gets
min(Jr, Jp) and the elites are chosen by that. Same cost as l3_critic. Overestimation is measured as for every
method on the score the planner used (min(Jr, Jp) of the chosen plan minus its real return); the same checks also
log Jr - J and Jp - J of that plan (fields over_raw_mean, over_l3_mean) for the mechanism check.
Protocol: stage 4 unchanged, Hopper, HalfCheetah, Ant (L3-end), seeds 10-19, after the stage 12b runs. Smoke run
first (seed 99, 1 short iteration, deleted).
Tests, per robot, seeds 10-19, paired by seed, not pooled:
- G1 optimism: l3_agree - single overestimation, 95% CI below 0.
- G2 reward: l3_agree - single, CI > 0 and at least 9 of 10 seeds positive (sign p < 0.05).
- G3 versus the critic: l3_agree - l3_critic overestimation, CI below 0. Reward difference reported, no claim
  unless its CI excludes 0.
- Mechanism (descriptive): over the checks, the share of chosen plans with g > 0 and the mean of Jp - J against
  Jr - J.
Reading, fixed now: agreement scoring becomes the paper's recommended use of the layer on a robot only if G1 and
G2 hold there. If G1 holds and G2 fails, it is reported as removing optimism at a cost in reward, and the critic
stays the main result. If G1 fails on a robot, the proposition's practical prediction fails there and is reported
as such. Reported whatever the outcome.
Stage 14 code and paper (2026-11-16 11:10): l3_agree added to mbrl_compare.py on a copy, compiled and diffed before
the swap (additive; the l3_critic and other paths make the same calls in the same order, so the queued stage 12b
runs are unaffected). Queue: agree_smoke, then agree_{hop,hc,ant}_{10..19}, all gated on the smoke and placed after
the 25 stage 12b jobs; ETA about 10:30 on 2026-11-17. analyze_stats.py gained the four l3_agree pairs (no effect
until results exist). Paper: new section 3.5 "Correctors can add exploitable return (post hoc)" with Proposition 3
(corrector and agreement bounds) and the statement that it was written after stage 12 and is tested on new runs;
the impulse-budget proposition and the ablation details moved to the appendix (new Appendix "Ablations"), section
5.5 tightened; related work cites Chang et al. 2026 (search needs less overestimation more than accuracy; min over
value ensembles), Fujimoto et al. 2018 (clipped double Q) and Or 2026 (physics-check gate on PushT; no contact
physics, no projection vs gate comparison). Novelty check (two web searches, not exhaustive): no paper found that
compares a physics projection used as a corrector with the same constraint used as a critic, or that measures how
a projection changes planner exploitation. Main text ends at the bottom of page 8 (Impact statement on page 9);
the stage 14 results paragraph will need about 8 lines of cuts.

### 2026-11-16 20:10 - stage 12b run note
- Ant l3_critic seed 16 crashed at 16:10 (python exit code 139, segfault) after 3 of 6 iterations; no result file. Not a test outcome: re-queued unchanged as c10_ant_16r at the end of queue2.txt (after stage 14). Its partial log stays in logs/fail_Ant-v5_l3_critic_16_*.log.
- Ant critic iterations slowed from about 700 s to 1000-1750 s on seeds 17-18; GPU at 86 C with clocks 1620 of 2100 MHz (thermal throttling). Timing only; results unaffected.

### 2026-11-17 00:30 - stage 12b readout (critic, seeds 10-19; Ant critic 9 seeds until c10_ant_16r reruns)
All 24 other stage 12b runs finished; analyze_stats.py rerun; tests applied mechanically by readout.py (new, CPU only).
- K1-10 reward, critic - single: Hopper +0.163 CI [0.078, 0.264], 9/10, sign p 0.021 -> PASS. HalfCheetah +0.232
  CI [0.116, 0.332], 8/10, sign p 0.11 (Wilcoxon 0.0098) -> FAIL (negative seeds 16 and 19). Ant +0.273 CI [0.180,
  0.364], 9/9, p 0.0039 -> PASS on 9 seeds; the sign test passes whatever seed 16 gives (9/10 or 10/10).
- K2-10 optimism, critic - corrector: Hopper -2.92, 0/10 positive; HalfCheetah -9.25, 0/10 -> PASS both. Ant stays
  at five seeds by design (-21.4, 0/5).
- K3-10 ensemble, critic - pets: Hopper +0.116 CI [0.008, 0.227] -> PASS (above); HalfCheetah -0.067 CI [-0.196,
  0.075] -> PASS (includes 0); Ant -0.181 CI [-0.276, -0.089], 1/9 -> FAIL.
- Also: critic - corrector reward on Hopper -0.243, 1/10 (the corrector earns more on Hopper); critic overestimation
  below single on all three (Hopper -0.73 CI [-1.32, -0.18]; HalfCheetah -13.5; Ant -11.2).
Reading applied as fixed: the ten-seed reward claim is made for Hopper and Ant only; the abstract says "two of
three robots at ten seeds" and gives HalfCheetah 8 of 10; the five-seed stage 12 test stays as the original test.
"Less optimism than the corrector" kept (K2-10 passed). Paper: abstract, intro, contribution 2, Figure 1 caption
and panel d (ten-seed critic), section 5.6, conclusion, Appendix A (declared-extension paragraph with K1-10..K3-10
outcomes, new Table tab:extra10 generated by make_tables.py from stats_review.json). Lines marked
"% PROVISIONAL: Ant critic 9 seeds" are updated when c10_ant_16r lands. Main text again ends on page 8 (cuts: two
abstract words, related-work and conclusion phrasing, merged K3 sentence); 15 pages in all.
Stage 14 started: agree_smoke passed (Hopper and Ant, over_raw_mean logged, seed-99 files removed) at 00:27.

### 2026-11-17 10:55 - stage 14 interim (not the readout; tests are read at ten seeds per robot)
- Laptop slept 05:35-09:19 (System events 42/107); the HalfCheetah agree seed 11 run paused in iteration 3 (13705 s)
  and resumed; protocol has no wall-clock dependence, so the run is kept. Hopper agree runs take ~263 s/iteration vs
  ~131 s for the Hopper critic (smoke 33 s vs 14 s); HalfCheetah agree matches its critic (~255 s). Cause not
  profiled (no torch beside a run); timing only.
- Hopper complete (10 seeds): G1 PASS (agree - single overestimation -2.62, CI [-3.50, -1.83], 0/10), G2 PASS (reward
  +0.083, CI [0.042, 0.127], 9/10, p 0.021), G3 PASS (agree - critic overestimation -1.89, 0/10). Reward vs critic
  -0.080 CI [-0.186, 0.014] (no claim); vs corrector -0.323 (1/10); vs pets +0.035 CI [-0.021, 0.115], optimism vs
  pets -0.14 CI [-0.80, 0.64]. Mechanism: projection gain g > 0 on 37% of chosen plans; raw-model optimism of the
  chosen plans 3.87 vs 4.87 for single's own plans (so not only the min operator lowering the measured score).
- HalfCheetah 5 of 10 seeds so far: G1 and G3 on track (-13.5, -1.6), reward +0.113 (4/5), below the critic by
  0.21 (0/5).

### 2026-11-17 13:30 - stage 14 planar readout (final, 10 seeds) + exact bootstrap

Planar agreement runs finished 13:03 (20/20, no fail logs). Ant agreement started 13:03.

Readout (readout.py on the exact-bootstrap stats; pre-registered reading applied):
- Hopper: G1 PASS (agree - single overestimation -2.624 [-3.504, -1.829], 0/10); G2 PASS (reward +0.083
  [+0.042, +0.128], 9/10, sign p 0.0215); G3 PASS (agree - critic overestimation -1.893 [-2.553, -1.464], 0/10).
  Reported only: agree - critic reward -0.080 [-0.189, +0.016] 4/10; vs pets reward +0.035 [-0.020, +0.113],
  overestimation -0.136 [-0.807, +0.655]; vs corrector reward -0.323 (1/10).
- HalfCheetah: G1 PASS (-15.107 [-17.202, -13.097], 0/10); G2 PASS (+0.166 [+0.097, +0.240], 9/10, p 0.0215);
  G3 PASS (-1.653 [-2.198, -1.180], 0/10). Reported only: agree - critic reward -0.066 [-0.186, +0.081] 3/10;
  vs pets reward -0.133 [-0.286, +0.036] 3/10, overestimation -3.917 [-5.218, -2.612] 1/10 (p 0.0215);
  vs corrector reward +0.059 [-0.060, +0.173].
- Reading: G1 and G2 hold on both planar robots, so agreement scoring is the recommended use there.
  (The 5-seed interim had suggested a reward cost vs the critic on HalfCheetah; at 10 seeds the
  difference is -0.07 with a CI that includes zero.)
- Mechanism (descriptive): raw-model overestimation of selected plans Jr-J 3.87 (Hopper), 17.13 (HC) vs
  single 4.87, 25.19; share of selected plans with g>0: 0.37, 0.16.

Bootstrap fix (methods change, declared in Appendix A): analyze_stats.py used one rng(0) stream shared
across all comparisons, so every CI depended on which other comparisons existed; many paper CIs were
typed from different states of that stream and could not be reproduced. Five-seed CI ends also moved
by ~0.005 between streams, and the Ant corrector Q1 lower bound flipped sign (-0.0063 vs +0.0003).
Now: exact bootstrap percentile interval (all n^n resamples via C(2n-1,n) multisets with multinomial
weights; the 10k-resample procedure's limit). Check: no pre-registered decision changes; Ant Q1 exact
lower bound +0.0003 (holds, barely, as the paper already said). Old stats kept in
results/stats_review_sharedrng.json.

Paper changes: tab_paired and tab_paired10 are now generated by make_tables.py (no hand-typed CIs);
five prose CIs updated to exact values (L3-single Hopper 5 seeds [0.19, 0.51], HC [-0.02, 0.31],
L3-ss Hopper [0.19, 0.45], ss+L3-ss HC overestimation [-9.6, -0.3], Ant Q1 [0.0003, 0.23]);
the remaining unmatched CIs come from other analyses (rho, stage 4 L1, appendix L884) and are unchanged.
Section 5.6 rewritten compactly with a stage 14 paragraph (planar results; Ant pending, PROVISIONAL tags);
Appendix A gains the stage 14 declaration, mechanism numbers, bootstrap note, and the variational-latent
failure (moved from the conclusion). Page fit: Physics-against-exploitation folded into Physics priors,
Ablations now a run-in paragraph, small trims. Main text ends on page 8 with ~0 lines of slack.

GPU: SW thermal slowdown active at 89-90 C, SM clock 210-600 MHz of 2100, ~18 W, CPU 15-25%, on AC.
Cooling is impaired (airflow); Ant runs will be slow until it is fixed physically.

### 2026-11-17 13:55 - Ant crashes are GPU driver faults; rerun policy
- Ant l3_agree seed 10 died at 13:48:36 (exit 139) after 2 of 6 iterations (iter 0: 1378 s, iter 1: 1097 s;
  partial log logs/fail_Ant-v5_l3_agree_10_1794903516.log). The Windows System log has an nvlddmkm event 153
  ("Error occurred on GPUID: 100") at 13:48:36, and another at 16 Nov 16:10:08, the exact second the Ant
  critic seed 16 run died. No TDR (Display 4101) events. So both crashes are GPU/driver faults, not Python
  errors; both on the heaviest workload (Ant L3-end critic/agree) with the GPU hot (86-90 C, SW thermal
  slowdown). Heat is the likely trigger but this is not proven.
- Policy (declared now, before any further outcome): a run that dies with exit 139 is re-queued once,
  unchanged (same seed, same code); a second crash of the same seed, or any non-139 failure, stops the
  automatic handling for a manual look. Crashed runs are reported in Appendix A. agree_ant_10r appended.
- Background watcher scratchpad/watch_ant.sh applies the policy and wakes Claude when all Ant runs are done.

### 2026-11-21 17:40 - queue restart after a 4-day stop
- The worker died with the laptop around 16:16-16:45 on 17 Nov (no events in between; reboot 21 Nov 14:42).
  Done before the stop: Ant agree seed 11 (15:11). Seed 12 was at iteration 3 of 6; its partial log is kept as
  logs/interrupted_Ant-v5_l3_agree_12_*.log. Not a crash and not an outcome: stale locks (lock2_agree_ant_12,
  lock_Ant-v5_l3_agree_12) removed and the run restarts from scratch, unchanged.
- Remaining: Ant agree 12-19, agree_ant_10r, c10_ant_16r (10 runs). Worker2 restarted; watcher restarted.

### Stage 15: physics agreement vs ensemble agreement (declared 2026-11-21 19:20, before any code or run)
Question a reviewer will ask first: is agreeing with the robot's physics better than agreeing among learned
models? Method pets_min: the same 5-member ensemble and CEM as pets (each member propagates its own trajectory),
but every plan is scored by the minimum of the five members' returns instead of their mean: a pessimistic
ensemble, parameter-free like agreement scoring's min. All 400 samples are scored this way. Overestimation is the
planner's score (the min) minus the real return, as for agreement. Hopper, HalfCheetah, Ant; seeds 10-19, paired
with l3_agree, single and pets. Statistics as everywhere (exact bootstrap CI, exact sign test).
- E1 (sanity): pets_min less optimistic than single (overestimation CI < 0).
- E2 (main, reward): l3_agree - pets_min. "Beats" if CI > 0 and at least 9 of 10 seeds; "matches" if the CI
  includes 0; "loses" if CI < 0.
- E3 (optimism): l3_agree - pets_min overestimation, same three-way reading.
Reading fixed now: the paper states E2 and E3 per robot as found. Where agreement loses, the paper says five
learned models with pessimism earn more there than one model with physics, and gives both wall-clock costs.
No outcome changes the method. Smoke first: Hopper, seed 99, 1 iteration of 30 steps after 300 random steps,
for pets_min and both stage 16 variants; the smoke result files are deleted.

### Stage 16: agreement scoring with a wrong robot model (declared 2026-11-21 19:20, before any code or run)
The layer is built from a copy of the robot model with wrong inertial parameters; the simulated world is
unchanged. l3m12_agree: every link's mass and rotational inertia x1.2 (systematic error). l3mr_agree: each link's
mass and inertia scaled by its own factor drawn uniformly from [0.7, 1.3], drawn once per run from
rng(1000 + seed). Derived constants recomputed with mj_setConst. Agreement scoring otherwise identical to
l3_agree. Hopper and HalfCheetah, seeds 10-14.
- R1: reward above single (CI > 0). R2: overestimation below single (CI < 0). Per robot and variant.
- Descriptive: difference from l3_agree with the true model, same seeds.
Reading fixed now: if R1 and R2 hold in all four robot-variant cells, the paper says agreement scoring tolerated
these model errors; any failing cell is reported as the limit, with its numbers. With five seeds the sign test
cannot go below 0.0625, so the CIs decide (as in stage 4).
Queue order after the Ant stage 14 runs: smoke, stage 15 Hopper and HalfCheetah, stage 16, stage 15 Ant.

### 2026-11-22 12:10 - second restart; Ant seed 13 crash; manual power-offs
- Ant agree seed 12 finished 21 Nov 18:40. Seed 13 died at 18:55:17 (exit 139) right after starting, with an
  nvlddmkm event 153 at the same second (third GPU driver fault, now with the GPU at 86-87 C, so heat is not the
  whole story). By the declared policy the watcher re-queued it once (agree_ant_13r).
- Seed 14 was at iteration 1 when the laptop was powered off from the Start menu at 19:13 (event 1074, user
  initiated; also 19 Nov 00:37, 21 Nov 13:45, 22 Nov 04:00). Interrupted, not an outcome: partial log kept as
  logs/interrupted_Ant-v5_l3_agree_14_*.log, locks removed, restarts from scratch unchanged.
- With no worker running, queue2.txt was rewritten once (backup logs/queue2_backup_20261122.txt, same lines) to
  move agree_ant_13r up behind agree_ant_10r, so stage 14 finishes before stages 15-16 start.
- 12:15: to stop crash reruns landing after stages 15-16, the worker was stopped one minute into seed 14 (job
  scripts killed before python, so no false fail log), and one rerun line per remaining seed (agree_ant_14_rr ..
  19_rr) was inserted after agree_ant_13r (backup logs/queue2_backup_20261122b.txt). A rerun of a seed that
  succeeded exits at once (its result file exists); a crashed seed gets its one unchanged rerun, as declared.
  A second crash of any seed (including c10_ant_16r) stops the watcher for a manual look.

### 2026-11-22 17:15 - stage 13 (TD-MPC2) queued by the user
- The user approved running the official TD-MPC2 code and appended the jobs to logs/queue2.txt from their own
  terminal (the session's permission check does not let Claude run or queue the downloaded code). Lines 977-992:
  tdmpc2_smoke4 (Hopper, seed 99, --smoke), then tdmpc2_{hop,hc,ant}_{10..14}_d. Each real run starts only if
  the smoke run finished, and succeeds only if its result file results/stage13/{env}_tdmpc2_seed{s}.json exists.
- The older parked TD-MPC2 lines (813-860) stay locked by logs/lock2_tdmpc2_* and never run.
- Protocol unchanged from the stage 13 declaration and amendment (2026-11-11): commit 332f19e, the paper's
  rewards, 12,400 steps (10,000 random), score = mean reward per step over the last 800 training steps,
  seeds 10-14, paired comparison with l3 and single on each robot, reported either way; no overestimation.
- They run after stages 15 and 16 (end of the queue). Crash policy as for every run: one unchanged rerun
  after exit 139; anything else gets a manual look.

### 2026-11-22 21:45 - laptop sleep 19:22-21:22; stage 13 analysis prepared before any result
- The laptop slept from 19:22 to 21:22 (Kernel-Power 42, reason 0 = button or lid; the idle sleep timeout is
  "never", so it was not automatic). Ant agree seed 19 (started 18:43) was paused, not killed: no fail log, no
  driver event, the GPU resumed at 21:22 and iteration 4 started. A pause cannot change the result (nothing in
  a run reads the clock). Its iteration 3 "seconds" (7847) and its total_seconds include the two hours of sleep,
  so seed 19 is excluded from any wall-clock figure (the paper reports wall-clock only for L3 on the planar robots).
- Stage 13 analysis written now, before any TD-MPC2 result exists (backups *_before_s13.py):
  analyze_stats.py loads results/stage13/*_tdmpc2_seed*.json as method "tdmpc2" (score = reward_per_step_last800,
  the same quantity as the last two iterations) and adds l3 - tdmpc2 and single - tdmpc2 (declared) and
  l3_agree - tdmpc2 (descriptive), reward only, seeds 10-14. readout.py prints them with the mean reward per
  step of each method, no pass/fail (the declaration says "reported either way"). make_tables.py writes
  paper/tab_s13.tex. Tested on fake files in the scratchpad; with no TD-MPC2 data stats_review.json is
  byte-identical to the old script's output.

### 2026-11-23 23:30 - stage 14 final, stage 16 final, stage 15 planar; power loss; paper updated
- Ant stage 14 finished 23 Nov 01:24 (agree seeds 10 and 13 reruns after their exit-139 crashes, critic 16
  rerun). Readout at 10 seeds (exact bootstrap, exact sign test):
  G1 Ant -14.748 [-16.844, -12.463] 0/10; G2 Ant +0.264 [+0.197, +0.337] 10/10, p=0.0020;
  G3 Ant -3.521 [-5.033, -1.985] 1/10. G1-G3 PASS on all three robots, so by the declared reading
  agreement scoring is the recommended use on every robot. K1-10 Ant now 10/10 (+0.268 [+0.183, +0.351]).
  Mechanism Ant: Jr-J +20.35 (single 26.90), share g>0 0.29.
- Stage 16 (Hopper, HalfCheetah, seeds 10-14): R1 and R2 hold in all four robot-variant cells
  (reward vs single: hop m12 +0.068 [+0.024, +0.144], hc m12 +0.254, hop mr +0.077, hc mr +0.309; all R2 CIs
  far below 0). Declared reading: agreement scoring tolerated these model errors. Descriptive difference from
  the true model: -0.012, -0.003 (Hopper), +0.141, +0.196 (HalfCheetah).
- Stage 15 planar (seeds 10-19): E1 PASS on both. E2 Hopper MATCHES (+0.047 [-0.013, +0.119]), HalfCheetah
  LOSES (-0.410 [-0.487, -0.332], 0/10). E3: agreement is more optimistic than pets_min on both (LOSES).
  Ant at 7 of 10 seeds when written: E2 -0.238 [-0.353, -0.102], E3 +7.256 (provisional).
- Power loss: the laptop went to sleep about 09:29 on 23 Nov and lost power while asleep (Kernel-Power 41,
  SleepInProgress=4, no bugcheck, no power-button press); rebooted 11:07, worker not restarted until 23:12.
  Ant pets_min seed 17 was at iteration 3: interrupted, not an outcome. Partial log kept as
  logs/interrupted_Ant-v5_pets_min_17_*.log, both locks removed, rerun from scratch unchanged. Worker
  restarted 23:12 (hidden window, as before); watcher watch_s1516.sh (modes ant, then tdmpc2).
- Wall-clock: identical computations ran 2-4x faster on 23 Nov than in earlier weeks (Hopper agree 264 s per
  iteration on 17 Nov vs the stage 16 agreement variants 119 s on 23 Nov; Hopper pets 256 s vs pets_min 68 s).
  pets and pets_min share code except min vs mean (both train and propagate all five members), and the
  ensemble code is unchanged since 6 Nov, so the difference is the machine's state, not isolated. The paper
  now compares costs only within two days (pets_min 7 min per run on every robot; agreement 12 / 17 min on
  the stage 16 runs, 72-85 min on Ant) and moved the stage 5b wall-clock to Appendix A.
- Paper: abstract, intro, contribution 2, Figure 1 (panel d now has agreement; title "How the layer is
  used"), the critic paragraph (Ant 10 of 10), agreement paragraph (all three robots), a new stage 15/16
  paragraph, conclusion, Appendix A (G1-G3, mechanism incl. Ant, stage 15/16 declarations and outcomes, crash
  and power-loss accounting, wall-clock), Tables tab_s15 and tab_s16, proof of the agreement proposition moved
  to the proofs appendix. Main text trimmed back to 8 pages (16 total).

### 2026-11-24 00:30 - stage 15 final; TD-MPC2 smoke failed (CPU-only torch)
- Stage 15 Ant finished 24 Nov 00:09 (seed 17 rerun from scratch after the power loss). Final readout,
  seeds 10-19: E1 PASS on all three robots (Ant -22.690 [-24.995, -20.291] 0/10). E2: Hopper MATCHES
  (+0.047 [-0.013, +0.119]), HalfCheetah LOSES (-0.410 [-0.487, -0.332] 0/10), Ant LOSES (-0.267 [-0.350,
  -0.165] 1/10). E3: agreement more optimistic than pets_min on all three (Ant +7.943 [+6.817, +9.089]
  10/10). Same reading as at 7 Ant seeds; paper numbers updated, all PROVISIONAL marks removed.
- tdmpc2_smoke4 failed at once: TD-MPC2's train.py asserts torch.cuda.is_available(), and the TD-MPC2 venv
  has torch 2.7.1+cpu (torch/version.py), not +cu126 as the 2026-11-15 entry says; that entry was wrong
  (most likely a later dependency install replaced the CUDA wheel). All 15 _d jobs then skipped by design
  (no done_tdmpc2_smoke4) and the worker reached the end of the queue (00:10:18). No TD-MPC2 result exists.
- Fix: reinstall torch==2.7.1 from the cu126 index into tools/venv_tdmpc2 with uv (--no-deps, other packages
  untouched; the venv has no pip, so a first pip attempt did nothing). The rerun needs new queue names
  (tdmpc2_smoke5, _e), appended by the user as before; protocol unchanged.
- 01:00: uv reinstalled torch 2.7.1+cu126 (log logs/uv_torch_cu126.log). Checked: torch.cuda.is_available()
  True on the RTX 3050, a CUDA matmul runs, tensordict 0.8.3 / torchrl 0.8.1 / gymnasium 1.2.0 import and
  place tensors on cuda:0. TD-MPC2 code itself not run by Claude. Watcher started in tdmpc2 mode (smoke5,
  _e names); the user appends the 16 lines and starts the worker with one pasted command.
- 00:58: the user queued smoke5/_e and started the worker. smoke5 passed the CUDA check and failed in
  TD-MPC2's envs/__init__.py: gym.logger.set_level was removed in Gymnasium 1.0 (installed 1.2.0). The _e jobs
  skipped by design. Reading that file (not running it) showed two more problems:
  (1) make_env reads env.max_episode_steps through TensorWrapper, which Gymnasium 1.x no longer forwards
      (no Wrapper.__getattr__): would crash next. Confirmed with stand-in wrappers under gymnasium 1.2.0.
  (2) make_env sets cfg.seed_steps = max(1000, 5 * episode_length) = 5000, silently overriding the declared
      seed_steps=9999. Had the run got that far, TD-MPC2 would have had 5,000 random steps instead of the
      declared 10,000, against the stage 13 declaration.
  Fixed in the launcher only (TD-MPC2 code unchanged; backup baselines/tdmpc2_run_before_gym1fix.py):
  set_level shim (sets min_level), a max_episode_steps property on TensorWrapper forwarding to the inner
  Timeout wrapper, and a make_env wrapper that restores the declared seed_steps after TD-MPC2's override.
  The launcher now records seed_steps and episode_length in each result file, prints them in the smoke line,
  and asserts seed_steps equals the declared value. No protocol change. New queue names smoke6/_f (user).
- Not a change, noted for the paper: TD-MPC2's MuJoCo wrapper never seeds the environment (reset() without a
  seed), so its runs are not bit-reproducible per seed; network initialisation is seeded by set_seed.
- 02:50: tdmpc2_smoke6 PASSED in 0.6 min: 600 recorded steps, seed_steps used 499 (the declared smoke value,
  restored over TD-MPC2's 5000), episode length 1000, pretraining on seed data and agent steps both ran, mean
  reward of the last 100 steps 1.207. The 15 real runs (_f) follow in the queue.

### 2026-11-24 06:20 - stage 13 (TD-MPC2) complete; paper updated
- All 15 runs done (worker ended 06:19:38). Every result file: n_steps 12400, seed_steps 9999 (10,000 random
  steps with step 0), episode_length 1000. No failures, no reruns. Run time 10.5-14.2 min, except the first two
  Hopper runs (29.8 and 28.4 min; cause not isolated).
- TD-MPC2 mean reward per step (last 800 training steps), seeds 10-14: Hopper 1.724, HalfCheetah 0.933,
  Ant -0.073 (Ant seed 12 -0.823).
- Declared comparisons (reported either way, no pass mark), exact bootstrap / sign / Wilcoxon:
  Hopper  l3-tdmpc2 +0.744 [0.505, 1.080] 5/5; single-tdmpc2 +0.379 [0.128, 0.671] 4/5 (sign p 0.375)
  HalfCh. l3-tdmpc2 -0.655 [-0.965, -0.345] 0/5; single-tdmpc2 -0.799 [-1.085, -0.486] 0/5
  Ant     l3-tdmpc2 +0.625 [0.344, 1.075] 5/5; single-tdmpc2 +0.502 [0.247, 0.924] 5/5
  Descriptive: l3_agree-tdmpc2 +0.459 / -0.686 / +0.747 (5/5, 0/5, 5/5).
- Ranking of seeds 10-14 means (descriptive): TD-MPC2 is the lowest of every method on Hopper and Ant and the
  highest on HalfCheetah (0.933 vs pets_min 0.706, pets 0.515). Not tested why; TD-MPC2 bootstraps a learned
  value beyond its horizon, our planners search 15 steps without one.
- Paper: abstract sentence; main-text paragraph "A latent-space planner (stage 13)" in Section 5.6; the
  limitations sentence replaced (our planners have no learned value; TD-MPC2 earns more on HalfCheetah);
  conclusion "a pessimistic ensemble earns more on two and TD-MPC2 on one"; appendix A protocol, launcher
  shims, the two failed test runs, the unseeded TD-MPC2 env, run time; Table 8 (tab_s13). To keep the main text
  at 8 pages: ablation paragraph and two Related-work sentences shortened, stage 5a rerun numbers left to its
  table. Main text ends on page 8, 17 pages in total.

### Stages 17 and 18 (declared 2026-11-24 07:30, before any of their code was written)

Motivation: the three weaknesses of the current paper are (1) a pessimistic five-model ensemble (pets_min)
beats agreement on HalfCheetah and Ant at lower cost, so the clear wins are against a single model;
(2) small scale (2,400 agent steps); (3) a dense story. Stage 17 tests whether the layer adds to the best
statistical defence instead of competing with it; stage 18 tests whether the gains survive three times the
data. Both are reported either way. If a test fails, no variant of the method is tried in its place.

Stage 17: ensemble plus layer agreement, method pets_l3_agree.
- Model and planner exactly as pets_min (five members, CEM pop 400, 40 elites, 5 iterations, horizon 15,
  10,000 random steps, 6 iterations x 400 steps), and the layer exactly as l3_agree on each robot (Ant: the
  L3-end setting from its calibration file).
- Score: CEM first scores all 400 samples by pets_min's score, the minimum over the five members' raw
  returns. The best 80 by that score are re-scored by min(raw score, layer score), where the layer score is
  the minimum over the five members' returns with the layer applied after every imagined step. The best 40
  of the 80 by that are the elites. (A minimum over ten evaluators: five raw members, five projected.)
- Overestimation as in stage 14: the planner's score of the executed plan minus its real return.
- Seeds 10-19, Hopper, HalfCheetah, Ant. Compared with the existing pets_min and l3_agree runs, paired by seed.
- F1 (primary): pets_l3_agree minus pets_min in reward, per robot, read as BEATS (CI above zero and at least
  9 of 10 seeds positive), FAVOURS (CI above zero, fewer than 9 of 10), MATCHES (CI includes zero) or LOSES
  (CI below zero).
- F2: pets_l3_agree minus pets_min in overestimation: holds on a robot if the CI is below zero and at least
  9 of 10 seeds are lower.
- F3 (descriptive): pets_l3_agree minus l3_agree in reward; wall-clock per run.
- Reading: the paper says the layer adds to a pessimistic ensemble only on robots where F1 BEATS. Where F1
  MATCHES, it says the layer adds no reward on top of the ensemble there (and gives F2). Where F1 LOSES, it
  reports a failure. The paper's earlier statements about agreement against pets_min stay as they are.
- Statistics: exact bootstrap over all n^n resamples, exact sign and Wilcoxon tests, as for stages 12b-16.
- Crash policy as before: exit 139 gets one unchanged rerun; power or sleep interruptions restart from scratch.

Stage 18: three times the data (Hopper and HalfCheetah only; Ant is too slow for this budget on this GPU).
- Same protocol with 18 iterations x 400 steps instead of 6 (7,200 agent steps, 17,200 in total); score:
  mean reward per step over the last two iterations (16 and 17); results in results/stage18/.
- Methods single, pets_min, l3_agree, pets_l3_agree; seeds 10-14.
- L1: l3_agree minus single in reward holds on a robot if its CI is above zero. If it holds, the paper says the
  agreement gain persists at three times the data there; if not, that the gain there is a low-data effect.
- L2: pets_l3_agree minus pets_min in reward, read as in F1 with 5 seeds (BEATS needs CI above zero and 5 of 5).
- Descriptive: overestimation; reward per iteration for every method.

Order in the queue: one smoke job, stage 17 Hopper and HalfCheetah, stage 17 Ant, then stage 18. Estimated
GPU time from earlier runs: about 40 h for stage 17 (Ant about 2.5 h per run) and about 40 h for stage 18; the
smoke job measures it.
Writing (weakness 3): after the readout, the main text is restructured around the corrector-versus-critic
result and the stage 17/18 outcomes, whatever they are, with the stage history moved to the appendix.
- 07:55 stage 17/18 code (after the declaration above). mbrl_compare.py (backup mbrl_compare_before_s1718.py):
  method pets_l3_agree = five members, pessimistic (min over members), layer, agree; and an --out folder
  argument (default results/stage4, so nothing else changes). Existing methods unchanged (diff checked).
  logs/run_job3.sh = run_job2.sh with 18 iterations and results/stage18. Analysis written before any result
  (backups *_before_s1718.py): analyze_stats.py (stage 17 pairs on seeds 10-19; stage 18 keys s18_seeds10_14),
  readout.py (F1 four-way reading, F2, F3, cost; L1, L2, descriptive pairs, reward curves), make_tables.py
  (tab_s17, tab_s18). Tested on fake data in the scratchpad only; real outputs unchanged.
- Smoke (direct, GPU idle, seed 99, 1 iteration x 50 steps, results deleted): pets_l3_agree runs on all three
  robots. Time for 50 steps: Hopper 45 s (l3_agree 16, pets_min 13), HalfCheetah 50 s (22, 12), Ant 179 s (75).
  Estimated full runs: Hopper ~35 min, HalfCheetah ~40 min, Ant ~3.2 h.
- 08:00 70 jobs appended (s17_hop/hc/ant_10..19, then s18_{hop,hc}_{method}_{10..14}); worker started;
  watcher (scratchpad watch_s1718.sh) in s17p mode. Expected: stage 17 planar ~20:00 today, Ant ~26 Nov early
  morning, stage 18 ~27 Nov midday, if the laptop stays on.

### 2026-11-24 15:30 Concept video, version 2
- make_video.py rewritten for the paper's story (backup make_video_before_v2.py; v1 files kept as figures/video/*_v1.*).
  New scenes: "corrector or critic?" (per-seed change in over-optimism vs the plain model, three robots),
  three-robot reward result, stage 16 stress test, and a stage 17/18 scene that appears only for robots whose
  pre-registered reading is BEATS once all seeds are in (dry-run with fake stats in the scratchpad only; no fake
  number is in any output). Fine print now names the ensemble and TD-MPC2 results. Removal statistic switched to
  share of total (62%/89%, as the abstract). The v1 card "1 ≈ 5" removed.
- Render (CPU + OpenGL, no torch) runs beside stage 17 run s17_hop_14/s17_hc_*: wall time of the overlapping run
  may be slightly inflated (F-cost is a median over 10, so negligible; noted for honesty).
- To do once stage 17 (all 30) and stage 18 (all 40) are in: analyze_stats -> readout -> `make_video.py full` again.
- 16:28 First v2 render died at 105 s (numpy MemoryError, then "offscreen framebuffer not complete"): the machine ran
  out of commit (free 0.5-1.8 GB of 35.7). Big users: Chrome ~5.8 GB, VS Code ~6.1 GB, the stage 17 run 3.0 GB, and a
  soilx_v3_lite.py job from another Claude session (3.6 GB, started 16:19). Not touched. Stage 17 unaffected (5/20
  planar done, seed 15 running). Truncated v2 files replaced by the v1 copies. make_video.py now renders 15 s chunks
  (figures/video/parts, kept once finished) and exits 75 if free commit < 1.2 GB; a waiter (scratchpad
  render_v2b.sh) starts an attempt only at >= 4 GB free and resumes from the last chunk.

### 2026-11-24 17:52 Concept video v2 rendered

The memory-safe chunked render finished on its second attempt; the first stopped itself at frame 60 when free
commit fell to 0.8 GB, as designed. concept.mp4 is 127.0 s, 1920x1080, 3810 frames, with AAC audio (152.5 MB), and
concept_web.mp4 is 127.0 s at 1600x900 (8.0 MB). Checked 16 sampled frames plus full-resolution crops: every scene
is present, the 30 s chunk seam is clean, the end-of-scene Hopper numbers are 72.4 / 27.3 / 45.1 (model alone) and
44.4 / 27.3 / 17.0 (through the layer) as in the README, and the critic bar settles on the lower of the two scores.
Stages 17 and 18 are not in this render (scene 07 "Beyond ensembles" stays off until their readings are complete);
re-render with `make_video.py full` then.

### 2026-11-25 17:05 Restart after the 24 Nov stop; paper restructured before the stage 17/18 readout
- What happened: on 24 Nov the laptop slept for 6 s at 19:09; at 19:22 s17 Hopper seed 19 died in iteration 4 with
  exit 139 (segmentation fault; iterations 1-3 had slowed to 590-741 s from 275 s with free commit near 1.2 GB);
  HalfCheetah seed 10 started and was cut off when the laptop was shut down at 19:55; unclean reboots followed at
  23:14 and 23:15. No queue work ran for about 21 h. The watcher had re-queued the crash once at the end of the
  queue (r17_Hopper-v5_pets_l3_agree_19), as the declared crash policy allows.
- 25 Nov 16:50: stale locks lock2_s17_hop_19, lock2_s17_hc_10 and lock_HalfCheetah-v5_pets_l3_agree_10 removed
  (no result, no process; logged in logs/restarts.txt), worker restarted, watcher restarted in s17 mode. The
  rerun of Hopper seed 19 is the declared single rerun; it reproduces the first attempt's iterations exactly so
  far. The end-of-queue r17 line will find the result and exit at once. A second crash stops the watcher.
- New estimate (smoke-test times: HalfCheetah about 40-60 min, Ant about 3.2 h per run): stage 17 complete about
  27 Nov, stage 18 about 29 Nov, if the laptop stays on.
- Paper (weakness 3), done now so the structure is fixed before any stage 17/18 reading is known:
  main.tex restructured (backup paper/main_before_restructure.tex). Main text: protocol, theory, layer, then
  experiments as conservation vs action-coupled physics (stages 2-5a), corrector or critic (5b, 12, 14) with a
  new main table of every planner on every robot (tab_main.tex, seeds 10-19), robustness (16, ablations, 18) and
  stronger baselines (15, 17, 13). Stage-by-stage text (stages 2-4b, 5b per robot, 7, Walker2d/Ant gates) moved
  to a new appendix section "Stages not shown in the main text". Main text now ends on page 7.
- make_claims.py (new, CPU only) writes paper/claims_s1718.tex: every stage 17/18 sentence in the abstract,
  introduction, results and conclusion is generated from readout.json by the declared mapping (BEATS: adds to the
  ensemble; MATCHES: adds no reward, with F2; LOSES: failure; FAVOURS: CI above zero but below the seed bar, no
  claim; L1: persists / low-data effect). Until a stage is complete the macros print a red pending marker.
  Tested on fake data in the scratchpad covering all four readings and both L1 outcomes; real outputs untouched.
  It also writes tab_main.tex and, once stage 18 is complete, figures/fig_s18_curves.pdf.
- One wording correction from the ten-seed data while restructuring: on Hopper the semi-structured model gains
  +0.05 over single (CI [0.01, 0.10], 7 of 10), not "nothing"; the text now says it gains only +0.05 against the
  corrector's +0.41.
- Finalisation recipe when both stages are in: analyze_stats.py -> readout.py -> make_tables.py ->
  make_claims.py -> tectonic; check no "pending"/"TODO" in the PDF and that the main text ends by page 8; fill the
  appendix todo (crash reruns, F-cost caveat); then make_video.py full and the web encode.

### 2026-11-29 18:35 Queue stopped again; waiter instead of an immediate restart
- The machine was shut down on 27 Nov 18:29; s17 Ant seed 18 was cut off (no result, no fail log). Nothing ran
  from then until now. Stage 17: 28 of 30 (Ant seeds 18, 19 missing); stage 18: 0 of 40; the HalfCheetah seed 19
  sleep check has not run. Stale locks for Ant seed 18 removed; it restarts from scratch (declared rule).
- Another project (bcmid_work) is training on the same GPU (4.1 of 6 GB, free commit 2.3 GB), so the worker was
  not started beside it. logs/wait_then_worker.sh (hidden, log logs/waiter.log) starts the worker after that
  project has been gone for 20 min with at least 4 GB free commit. It does not survive a reboot.

### 2026-12-03 15:00 Stage 17 complete; stage 18 stopped at 10 of 40; second author
- Stage 17 is 30 of 30. F1 (pets_l3_agree minus pets_min, reward, 10 seeds): Hopper +0.038 CI [-0.001, +0.080]
  7/10 MATCHES; HalfCheetah +0.175 CI [+0.050, +0.289] 9/10 BEATS; Ant +0.235 CI [+0.105, +0.380] 9/10 BEATS.
  F2 (less optimistic) passes on all three. The HalfCheetah seed 19 sleep check has still not run, so the
  HalfCheetah reading stays provisional under the rule declared on 26 Nov.
- Stage 18 is 10 of 40 (Hopper only). Hopper l3_agree seed 12 was cut off on 30 Nov after 15:28 with no result;
  its locks were removed and it restarts from scratch (declared rule). The readout printed provisional 2-seed
  Hopper L1/L2 lines; no design or test was changed after seeing them.
- The other project (bcmid_work) is training again, so logs/wait_then_worker.sh was restarted, not the worker.
- The user says the paper has two authors, the user and Heli. The PDF is anonymous for review, so it is unchanged.

### 2026-12-03 15:45 Paper finalised without stage 18 (decision recorded before regenerating the text)
- No cloud credits; the laptop GPU is held by another project. The user asked for the final paper now.
- Stage 18 stands at 10 of 40 runs (Hopper only). The paper reads none of its tests: the abstract and
  conclusion say nothing about it, the results paragraph says it is declared, running and unread, and its
  table and figure are left out until all 40 runs exist. All of it will be reported, whatever it shows, in a
  later version. This does not depend on the provisional 2-seed Hopper lines the readout printed on 3 Dec
  (they favoured the layer, so leaving them out does not favour our claims).
- The appendix states the three run incidents (Hopper seed 19 segfault and declared rerun; Ant seed 18 and
  stage 18 Hopper agreement seed 12 restarted after interruptions) and that the HalfCheetah seed 19
  determinism rerun has not run, so HalfCheetah's F1 "beats" (9 of 10) could become "favours" if it differs.
- The stage 17 results paragraph now gives the ensemble's own run time beside the layer's (cost caveat:
  Ant 180 min per run against 7).
- Done 15:50. Built paper/Corrector_or_Critic_ICML2027_submission.pdf (19 pages, main text ends on page 7, no
  pending or TODO markers, anonymous). Also: the limitations now give the budget of the results actually read
  (12,400 transitions, 17,200 once stage 18 is read) and the cost; contribution 2 no longer mentions scaling with
  data until stage 18 is read. The video was not re-rendered (1.6 GB free memory, it needs 3 GB).
- Venue advice given to the user: ICML 2027 as a reach (22 Jan), RLC 2027 as the best-fitting conference
  (CFP not yet out; 2026 deadline was 5 Mar), Neural Networks (Elsevier) as the Q1 journal; TMLR fits well but
  aggregators list it as Q2. Declined to help evade AI detection; advised disclosure under each venue's policy.

### 2026-12-06 23:00 Exploratory analysis declared before running: what does the layer reject? (xai_reject.py)
- Asked for by the user ("explainability"). Exploratory and descriptive: no test, no claim of a gain, and it
  changes no earlier reading. It is reported whatever it shows, labelled exploratory in the paper.
- Protocol, fixed now: Hopper, HalfCheetah and Ant; fresh seeds 30, 31, 32; 10,000 random transitions and one
  training of the usual ensemble (40 epochs), as iteration 0 of every run. 30 start states per seed (reset, then
  0-20 random actions). From each, CEM (the usual settings, horizon 15) plans through raw member 0, i.e. the
  SINGLE planner. The chosen plan is rolled through the raw model; at every imagined step the layer projects the
  raw next state from the same raw state and action.
- Recorded: per velocity coordinate, the rejected change (raw minus projected), divided by that coordinate's
  standard deviation of real one-step velocity changes in the warm-up data; the same on 2,000 held-out real
  transitions as the control (the layer should reject little of what really happens); per horizon step, the
  reward of the raw imagined trajectory, of the trajectory rolled with the layer as a corrector, and of the
  real simulator executing the same plan.
- Figure: per-coordinate rejected change (plans vs real control) and reward by horizon step. If Ant fails to run
  it is dropped and said so. Seeds are summarised by their mean with the three values shown.
- 20:22 today the machine rebooted again; the queue stopped at 14 of 40 stage 18 runs. This analysis runs
  first on the idle GPU (about half an hour), then the worker restarts.
- Result (6 Dec, 23:55; results/xai, 9 of 9 runs, Ant included). Mean rejected change per coordinate, plans vs
  real control: Hopper 0.084 vs 0.008, HalfCheetah 0.236 vs 0.025, Ant 0.44 vs 0.059 (ratio per seed 7.2-11.8).
  Root vs joint coordinates per seed: Hopper 1.5-1.8x, HalfCheetah 2.7-3.7x, Ant 2.2x. 15-step returns
  raw / with layer / real: Hopper 24.3 / 23.3 / 23.8 (raw plans barely optimistic; the layer undershoots),
  HalfCheetah 10.6 / 1.7 / -1.1, Ant 25.2 / 17.9 / 12.8. Added to the paper as an exploratory paragraph and
  Figure 4 (make_xai_fig.py), with a compute paragraph (system configuration) and two outlook sentences that
  say none of it is tested. Main text still ends on page 8. No earlier reading changed.
- visualtorch was not used: it draws only the plain MLP, and torch must not be imported beside a run.
- Queue restarted 23:50 by the chain; s18 Hopper agreement seed 12 is on its one declared rerun after exit 139.
- 7 Dec 00:40. New system overview figure (make_system_fig.py, figures/fig_system.pdf, drawn in the stacked-block
  style, CPU only) is Figure 3 in the main text; the layer's computation diagram moved to the appendix. Every
  outcome label in it restates a reading already in the paper. 21 pages, main text ends on page 8.
- 7 Dec. Presentation pass after a survey of OptNet, cvxpylayers, SSRL, PETS, TD-MPC2, ContactNets and PWM:
  the system figure is now black and white (solid = from the model file, grey = learned, dashed = data, hatched =
  optimisation, with the projection's equation inside; colour version kept as make_system_fig_colour.py), and
  the experiments open with four research questions pointing to their subsections. No result changed.
  Main text still ends on page 8. A background watcher (scratchpad watch_s1718.sh all) monitors the queue.

### 2026-12-07 19:10 Queue complete: sleep check matches; stage 18 not yet read when this was written
- chk_s17sleep_hc19 reproduces the original HalfCheetah seed 19 (pets_l3_agree) exactly: reward in all six
  iterations identical, last-two mean 0.954 in both. The sleep did not change the result, so HalfCheetah F1
  (BEATS) is no longer provisional.
- Stage 18 is 40 of 40. Next: analyze_stats.py, readout.py, make_tables.py, make_claims.py as written before
  any result; no test is changed.
- Stage 18 read: L1 PASS Hopper (+0.131 [0.028, 0.237], 4/5) and HalfCheetah (+0.235 [0.143, 0.308], 5/5).
  L2 BEATS on Hopper (+0.239 [0.106, 0.374], 5/5), MATCHES on HalfCheetah (+0.034 [-0.020, 0.080], 3/5). This is
  the reverse of stage 17 (Hopper matched, HalfCheetah beat), so the gain over the ensemble is not stable.
- Wording change made AFTER reading: make_claims.py abstract and conclusion sentence for stage 18 named only
  the robot where L2 holds; it now also names the robot where it does not. No test or reading changed.
- 7 Dec evening. Reframed abstract and related work (where in the planner physics acts; backups
  main_before_reframe.tex, refs_before_reframe.bib); four citations added after checking their arXiv abstract pages.
- After reading stage 18: make_claims.py stage 17 and 18 paragraphs shortened for the page limit (backup
  make_claims_before_compact.py; long wording in results/before_s18_read/), contribution 2 and limitations
  updated, appendix run-incident text completed (adds HalfCheetah s10 stage 17 restart) and states both wording
  changes. Submission PDF replaced: 21 pages, main text and impact statement end on page 8.
- Open, not started: control that replaces the layer in agreement scoring with a second learned model.

## 2026-12-07 evening: method name and title

- The title now starts "Heliostat:" and the abstract names the layer Heliostat once. No result, test or reading changed.
- The author block is behind a switch that is off by default, so the review PDF stays anonymous. Built and checked: 21 pages, no unfinished markers, no identity strings in the anonymous PDF.
- The earlier PDF with the old title is in results/before_heliostat/.
- Before sharing this log as supplementary material it still needs an anonymity pass.

### Stage 19: second-learned-model control (declared 2026-12-07 21:30, before any code or run)

Question: agreement scoring takes the lower of two evaluators. Does its reward gain need the physics layer, or would
any second opinion do? The user approved this control on 2026-12-07.

Method twin_agree: identical to l3_agree except for the second evaluator. CEM ranks 400 plans with member 0; the top
80 are scored min(return under member 0, return under member 1). Member 1 is the second member of the 5-member
ensemble that every method already trains (own initialisation and bootstrap sample), so the training and data budget
are unchanged. No layer is applied.

Runs: Hopper, HalfCheetah, Ant; seeds 10-19; 6 iterations of 400 steps after 10,000 warm-up transitions (the stage 14
budget); 30 runs. Compared, paired by seed, with the existing l3_agree and single runs.

Reproducibility check, because those runs predate this code change: Hopper single seed 10 and Hopper l3_agree seed 10
are rerun with the patched code into results/check_s19. If either differs from its stored run in any logged quantity
other than wall-clock time, single and l3_agree are rerun for all 30 cells before S1-S3 are read.

Tests. Readings as in stage 17: BEATS = 95% exact bootstrap CI above zero and at least 9 of 10 seeds positive;
FAVOURS = CI above zero with fewer seeds; LOSES = CI below zero; otherwise MATCHES.
- S1 (primary): reward, l3_agree minus twin_agree, per robot.
- S2: overestimation, l3_agree minus twin_agree. Physics is less optimistic if the CI is below zero and at least 9 of
  10 seeds are lower.
- S3: reward, twin_agree minus single, same readings, and its overestimation CI (does a learned second opinion help?).
- Descriptive: member-0 error on the chosen plan; minutes per run.

No seed is added or dropped after seeing results. A crashed run is rerun unchanged and reported. Nothing is read until
all 30 runs and both checks exist.

Paper wording, fixed now:
- S1 BEATS on all three robots: "A second learned model in the layer's place does not reproduce this reward gain on
  any of the three robots."
- Otherwise one sentence naming the robots under each reading: BEATS "a second learned model in the layer's place
  earns less than physics"; FAVOURS "earns less than physics, though not in 9 of 10 seeds"; MATCHES "does as well as
  physics"; LOSES "earns more than physics". It goes into the abstract and the conclusion.
- Kill rule: if S1 is not BEATS or FAVOURS on at least two of the three robots, the abstract says the reward gain does
  not require physics; "Known physics should therefore be tested as a judge ..." is replaced by a sentence saying a
  second learned model is a baseline any physics judge must beat; and the contributions stop crediting the reward gain
  to physics.
- S1-S3 are reported in a table whatever the outcome.

Prior: stage 15 already showed a minimum over five learned models earning more than agreement on two robots, so this
control may well remove the claim.

### 2026-12-07 21:36: stage 19 started; AI disclosure added

- Code: mbrl_compare.py gained twin_agree (backups *_before_s19.py); analyze_stats.py and readout.py gained S1-S3 before
  any run. Smoke test (1 iteration, 60 steps, scratch folder): the two models' errors on the chosen plan differ.
- Queue: 2 reproducibility checks, then 30 runs (s19_<env>_<seed>), worker started the same evening.
- Paper: "Generative AI disclosure" section added after the impact statement, covering research use as well as
  writing and figures. The authors have still to check code, numbers, proofs and references themselves.

- 2026-12-07 21:47: both stage 19 reproducibility checks (Hopper single and l3_agree, seed 10) match the stored runs exactly except wall-clock time, so no old run is rerun. 0 of 30 control results existed when this was written.
- 2026-12-08 00:58 (stage 19, no control results read): 26/30 done, 0 failures, laptop on mains. Runs took about 5 minutes each until 23:53 and 14 to 22 minutes after. A Playwright headless browser from outside this project is using CPU now; it started at 00:49, so the cause of the earlier slowdown is not confirmed. For S-cost, compare minutes per run only with this stated, or use the runs finished before 23:53.

### 2026-12-08: stage 19 results (read after all 30 runs and both checks existed)

- 30/30 runs, no failure or rerun. results/readout_s19.log has every line; paper/tab_s19.tex the table.
- S1 (primary, l3_agree minus twin_agree, reward): Hopper +0.082 [-0.010, +0.177] 7/10 MATCHES; HalfCheetah +0.011
  [-0.079, +0.112] 5/10 MATCHES; Ant +0.008 [-0.076, +0.105] 5/10 MATCHES.
- S2 (overestimation): holds on HalfCheetah only (-2.64, 9/10 lower). On Ant the learned control is the less optimistic
  one (+1.47, 9/10). Hopper unresolved.
- S3 (twin_agree minus single, reward): Hopper +0.001 MATCHES; HalfCheetah +0.156 FAVOURS (8/10); Ant +0.256 BEATS
  (10/10). Overestimation lower on all three in 10/10.
- KILL RULE MET (S1 neither BEATS nor FAVOURS on any robot). Applied as declared: abstract says the reward gain does
  not require physics; the closing recommendation is replaced by the baseline a physics judge must beat; contributions
  no longer credit the reward gain to physics; the declared sentence naming the three robots is in abstract and
  conclusion.
- Noted, not a test: on Hopper the control gains nothing over single while the layer gains +0.08, and S1's interval
  barely includes zero. The paper states this in the results and the figure 1 caption. No seeds were added.
- Descriptive: member-0 error on the chosen plan 3.9 / 18.6 / 20.6 (l3_agree 3.9 / 17.1 / 20.4; single 4.9 / 25.2 / 26.9).
  Run times across dates differ by about 2.4x for identical jobs, so only same-evening Hopper times are quoted.
- Paper changes: new results paragraph and appendix table; figure 1 panel d and the main table show the control; system
  figure text, impact statement, limitations, related work updated. To keep 8 pages: reachable-sets figure and the
  lemma statement moved to the appendix, intro no longer repeats the stage 17/18 sentences, conclusion tightened.
  Backups in results/before_s19_readout/. Both PDFs rebuilt: 22 pages, main text ends on page 8.
- Not controlled and said so in the paper: stages 17/18 (ensemble plus layer) and stage 5a removal shares.
- The video still shows the old claim and must not be used until it is re-made.

### 2026-12-09: repositioning, official ICML 2027 template, timing, video v3

No new experiments. Changes to presentation only; every number is unchanged.

- Title is now "Heliostat: Corrector, Critic, or Just a Second Opinion? Pre-Registered Tests of Action-Coupled
  Physics in Model-Based Planning". The abstract asks two questions (where physics should act; whether the benefit
  is due to physics) and the introduction has a paragraph "Is it the physics?".
- Post hoc timing (not pre-registered, untrained weights, idle GPU, median of 10 decisions): one planning decision
  takes 237 / 330 / 1294 ms with the layer as second opinion against 94 / 68 / 98 ms with a second network and
  45 / 34 / 47 ms with one model (Hopper / HalfCheetah / Ant). Within a layer call the largest part is the
  contact-free motion (4-5 substeps of forward kinematics, mass matrix and a linear solve), not the contact solve.
  Reported in the conclusion as "measured after the runs". The layer must not be called lightweight.
- The paper now uses the official icml2027.sty and .bst (downloaded from media.icml.cc into tools/icml2027_style,
  copied to paper/). Figure 1 is a full-width float after the abstract; the exploratory "what the layer rejects"
  figure moved to the appendix so the main text ends on page 8. Section titles follow the call: "Impact
  Statement" and "AI Disclosure Statement". 23 pages. Backups in results/before_reposition/.
- ICML 2027 rules read from icml.cc on this date: contribution type must be chosen ("Negative Results" exists);
  an AI Disclosure Statement is mandatory; a paper whose authors have no prior paper at the listed venues is
  allowed, one per author; OpenReview profiles by 31 Dec 2026; abstract 14 Jan, paper 22 Jan 2027 AoE.
- release/heliostat_supplement.zip: anonymised code, this log (as PREREGISTRATION_LOG.md), job scripts with the
  machine path removed, and the run logs of the main comparisons.
- Video v3 (make_video.py): the "beyond ensembles" scene is replaced by "the control" (stage 19 bars for the
  plain model, the physics critic and the second-model critic); captions, tagline and fine print no longer credit
  the reward gain to physics. Version 2 is kept as concept_v2.mp4 and must not be shared.
