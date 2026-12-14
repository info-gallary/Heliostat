# Code map

Run scripts from the repository root: `python code/<script>.py`. The scripts share
flat imports within this directory; this organization preserves those imports and
the existing relative `results/`, `figures/`, and `paper/` paths.

| Purpose | Entry points |
| --- | --- |
| Planar and spatial rigid-body/contact models | `robot_torch.py`, `robot3d.py` |
| Conservation and action-coupled constraints | `newton_layer.py`, `physics_layer.py`, `physics5.py`, `physics5d.py` |
| Main planner and controls | `mbrl_compare.py` |
| Energy, momentum, exploitation probes | `energy_check.py`, `momentum_check.py`, `exploit_test.py`, `exploit_test2.py` |
| Calibration and ablations | `calibrate_l3.py`, `ablate_l3.py`, `diag4b.py` |
| Other learners | `stage10.py`, `stage10_k1.py` |
| Statistics and declared decisions | `analyze_stats.py`, `readout.py` |
| Earlier stage analyses | `analyze*.py` |
| Paper tables and generated claims | `make_tables.py`, `make_claims.py` |
| Figures | `make_figures.py`, `make_visuals.py`, `make_system_fig*.py`, `make_xai_fig.py` |
| Diagnostic explanations | `xai_reject.py` |
| Optional demos/media | `demo_record.py`, `make_gifs.py`, `make_video*.py` |

Media scripts include Windows font paths and external rendering/encoding dependencies.
They are not required for the CPU statistics check. Training and CUDA graph execution
require the GPU environment; the CPU check is not an end-to-end training reproduction.
