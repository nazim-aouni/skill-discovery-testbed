# Reproducing the study

## Setup

Use Python 3.11 or newer. From the repository root, create and activate a virtual environment, then install the project.

```text
python -m pip install -e .
```

This installs the `reproduce` command in the active environment. For practical neural runtimes, use a CUDA GPU and a compatible PyTorch installation. CPU execution is supported by the learner scripts but can take much longer.

## Run

```text
reproduce
```

The command runs imitation training for seeds 0 and 1, scores the greedy outputs, then runs temperature sampling and best-of-N evaluation for seed 0. It uses 128 samples per input at temperatures 0.1–1.0 and 1.5. The test-time runner writes per-run scores, combined metrics and plots. Scoring uses the paper's discovery rule, D > 0.

The last step generates the main metric figures from the new scores. Auxiliary figures use the included curated tables for examples, training-data distribution and sample composition. The test-time runner also saves its own figures alongside the new analysis. If test-time evaluation is skipped, the plotting step uses the saved test-time tables.

## Options

```text
reproduce --dry-run
reproduce --skip-training --work-dir .reproduction-saved
reproduce --skip-training --skip-test-time --work-dir .reproduction-plots
reproduce --skip-plots
reproduce --help
```

- `--skip-training` uses the included checkpoints and saved imitation scores.
- `--skip-test-time` skips temperature and best-of-N evaluation.
- `--skip-plots` skips figure generation.
- `--batch` changes the test-time sampling batch size. Use a new work directory when changing it.
- `--workers` sets the number of CPU scoring workers.
- `--work-dir` selects an output directory. The default is `.reproduction/`.

## Outputs and resuming

Outputs are written under `.reproduction/experiments/` by default. Imitation runs are in `imitation/`, and test-time results are in a timestamped `test_time__/` directory. Figures from the curated tables are in `.reproduction/experiments/results/aggregated/figures/`. The saved results in the repository remain unchanged.

Run the same command again to resume an interrupted run. The command checks the source files and settings before reusing a work directory. If the directory contains an older run or you change training mode or batch size, choose a new `--work-dir`. A failed test-time job leaves its logs in the run directory.

Neural results can vary with hardware and software versions. The command reproduces the study's workflow and settings; exact bitwise agreement across machines is not guaranteed.

