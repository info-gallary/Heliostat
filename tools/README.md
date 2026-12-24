# External tools (not vendored)

The local `tools/` directory may contain downloaded executables, environments and
third-party source. These are deliberately excluded from version control.

The TD-MPC2 adapter expects the upstream repository at `tools/ext/tdmpc2`:

```bash
git clone https://github.com/nicklashansen/tdmpc2.git tools/ext/tdmpc2
git -C tools/ext/tdmpc2 checkout 332f19e4aba4bffe2dc736f45ea7f7bdc585903a
```

Follow that revision's installation instructions in a separate environment. The
adapter `baselines/tdmpc2_run.py` implements the paper's reward and Gymnasium wrapper
compatibility; inspect it before comparing to upstream benchmark scores.

The paper is built with Tectonic or another LaTeX installation; its source is kept
outside this repository. Do not publish downloaded executables or virtual environments.
