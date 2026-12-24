# Reproducing the artifact

All commands below run from the repository root. Active scripts moved from the
root into `code/`; their internal imports and result paths are preserved. The
historical research log is unchanged, so its old script commands need that prefix.

## CPU: recompute the reported analysis

Use Python 3.12 and a fresh virtual environment:

```bash
python -m venv .venv
# Windows PowerShell: .venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/verify_artifact.py
python scripts/reproduce_analysis.py
```

The reproduction check copies the evidence into a temporary directory, executes
`analyze_stats.py`, `readout.py`, `make_tables.py`, and `make_claims.py` in that order,
then compares the two JSON summaries against the supplied outputs. The generated
LaTeX tables are compared as well when the paper folder is present; the paper is not
part of this repository, so a fresh clone skips that comparison and says so.
Generated plot PDFs are not compared byte-for-byte. It does not rerun RL
training, certify the proofs, or validate the original chronology of experiments.

To intentionally regenerate outputs in the working tree:

```bash
python code/analyze_stats.py
python code/readout.py
python code/make_tables.py
python code/make_claims.py
python code/make_figures.py
```

These commands overwrite derived outputs. Commit or back up your work first.
The paper's separate visualization scripts are listed in `code/README.md`.

## GPU: rerun experiments

The supplied environment reports Python 3.12, PyTorch 2.6.0+cu124, MuJoCo 3.17.0,
Gymnasium 1.2.0, NumPy 2.4.6, and SciPy 1.17.1. These are observed packaging-time
versions, not proof that every historical experiment used the identical environment.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python code/mbrl_compare.py --help
python code/mbrl_compare.py --envs Hopper-v5 --methods twin_agree --seeds 10 --iters 6 --steps 400 --warmup 10000
```

The recorded work used a laptop GPU with 6 GB memory. CUDA graphs are used in the
physics planner; CPU execution is not an equivalent full-training configuration.
Use a separate checkout for training because default output paths overlap the
supplied evidence. The paper and research log document seeds, methods, gates,
hyperparameters, and runtimes. A fresh full experiment campaign was not run as
part of this file organization.

TD-MPC2 has its own dependencies and pinned upstream revision. See
`tools/README.md`; do not install its dependency stack into the analysis environment.
Run its adapter from the repository root as `python baselines/tdmpc2_run.py --env
Hopper-v5 --seed 10`. The `--smoke` option uses the adapter's short-run mode.

## Code supplement

```bash
python scripts/build_supplement.py
```

The generated `release/heliostat_review_code.zip` contains code, evidence,
dependencies, and a copy of the original research log. It omits the public README,
author-bearing paper sources, old copies, environments, and large media. It performs
a limited known-identity scan and adds hashes; the authors must inspect the actual
archive for anonymity and completeness. The archive is generated locally and is
not committed.

## Provenance limits

The original folder was not a Git repository. The new initial commit timestamps
publication of this organized snapshot; it cannot establish when hypotheses were
written relative to the original runs. Preserve any independently timestamped
registration, external log, or prior repository history that supports that claim.
Excluded checkpoints and media remain local and can be deposited separately with
versioned download instructions if needed for evaluation.
