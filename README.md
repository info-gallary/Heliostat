# Heliostat

**Corrector, Critic, or Just a Second Opinion?**  
Pre-Registered Tests of Action-Coupled Physics in Model-Based Planning

Research code and recorded results for an intended ICML 2027 submission. This is
a research artifact, not an accepted conference paper or a robot safety system.

Heliostat projects learned robot velocities onto an action-coupled contact set.
The experiments compare using that projection as a corrector, critic, or pessimistic
agreement score. Agreement improves over a single model, but its reward advantage
over a second learned-model control is not established. Failed tests and scope
limitations are part of the reported result.

## Start here

- [Paper source](paper/main.tex) and [anonymous draft PDF](paper/Heliostat_ICML2027_submission.pdf)
- [Reproduction instructions](docs/REPRODUCIBILITY.md)
- [Submission readiness and assessment](docs/ICML2027_READINESS.md)
- [Original dated research log](RESEARCH_NOTES.md)
- [Code map](code/README.md) and [recorded result inventory](results/README.md)

## Layout

```text
code/          active physics, planning, analysis, and visualization scripts
baselines/     adapter for the separately installed TD-MPC2 baseline
results/       per-run JSON, derived statistics, small calibration artifacts
figures/       paper figures (PDF and PNG)
paper/         LaTeX source, generated tables, bibliography, styles, draft PDFs
docs/          reproduction, submission assessment, historical outline
scripts/       artifact verification, reproduction checks, supplement packaging
.github/       CPU artifact checks
```

Superseded files remain in the local ignored `archive/`, with a move manifest.
Downloaded tools, virtual environments, old release copies, checkpoints, videos,
and machine-specific queue logs are excluded from Git. Nothing in the original
research log was rewritten. Its historical commands refer to the old flat layout:
prepend `code/` to Python script paths and run from the repository root.

## Quick check (no GPU)

```bash
python scripts/verify_artifact.py
python -m pip install -r requirements-analysis.txt
python scripts/reproduce_analysis.py
```

For training, install the CUDA environment described in the reproduction guide,
then, from the repository root:

```bash
python code/mbrl_compare.py --envs Hopper-v5 --methods twin_agree --seeds 10 --iters 6 --steps 400 --warmup 10000
```

This command runs an experiment and may overwrite the corresponding recorded run;
use a separate checkout for new experiments. The reproduction check uses a temporary
directory and does not overwrite the supplied results.

## Submission and reuse

This public repository identifies the authors and must not be linked as the anonymous
review artifact. Generate and inspect a separate code supplement using
`python scripts/build_supplement.py`; see the submission checklist before uploading.
The author-named preprint is not the review PDF. No new software license has been
selected on the authors' behalf. Third-party style files retain their existing notices.
