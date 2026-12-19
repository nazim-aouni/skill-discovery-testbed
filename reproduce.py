"""Reproduce the sorting study using the scripts and checkpoints in this repository."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

TAUS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5)
MARKER = ".skill-discovery-reproduction.json"
TRAINING_FILES = ("sd_neural.py", "neural_tokens.py", "job_runner.py")
FIXED_FILES = (
    "configs/main_experiments/imitate_transformer.yaml",
    "experiments/scripts/run_test_time_evaluation.py",
    "models/evaluation/score_neural.py",
    "utils/scripts/make_figures.py",
)


def find_repo(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit else [Path(__file__).resolve().parent, Path.cwd()]
    for candidate in candidates:
        if candidate is None:
            continue
        root = candidate.expanduser().resolve()
        if (root / "sortenv/__init__.py").is_file() and (root / FIXED_FILES[0]).is_file():
            return root
    raise ValueError("Repository not found. Run from its root or pass --repo-root.")


def source_files(root: Path, saved: bool) -> list[Path]:
    files = list((root / "sortenv").rglob("*.py"))
    files += [root / "models/training" / name for name in TRAINING_FILES]
    files += [root / name for name in FIXED_FILES]
    files += list((root / "experiments/results/aggregated").glob("*.csv"))
    if saved:
        files += [root / "experiments/results/raw/imitation/analysis/discovery_metrics.csv"]
        for seed in (0, 1):
            folder = root / f"models/weights/imit_M_s{seed}"
            files += [folder / name for name in ("model.pt", "splits.json.gz")]
    return sorted(set(files))


def fingerprint(root: Path, files: list[Path]) -> str:
    digest = hashlib.sha256()
    for file in files:
        if not file.is_file():
            raise ValueError(f"Required source file is missing: {file}")
        digest.update(file.relative_to(root).as_posix().encode() + b"\0")
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def prepare_workspace(root: Path, work: Path, mode: str, digest: str, batch: int, dry_run: bool) -> None:
    if root.is_relative_to(work):
        raise ValueError("The work directory cannot be the repository or its parent.")
    for name in (".git", "sortenv", "configs", "experiments", "models", "utils", "docs", "tests"):
        if work.is_relative_to(root / name):
            raise ValueError(f"The work directory cannot be inside {name}/.")
    marker = work / MARKER
    expected = {"repository": str(root), "training": mode, "sources_sha256": digest, "batch": batch}
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != expected:
            raise ValueError("This work directory belongs to different settings or a source revision. "
                             "Choose a new --work-dir.")
    elif work.exists() and any(work.iterdir()):
        raise ValueError("The work directory is nonempty and has no reproduction marker. "
                         "Choose a new --work-dir.")
    if not dry_run:
        work.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def stage_scripts(root: Path, work: Path) -> None:
    for file in (root / "sortenv").rglob("*.py"):
        copy_file(file, work / file.relative_to(root))
    for name in TRAINING_FILES:
        copy_file(root / "models/training" / name, work / "neural" / name)
    for name in ("run_test_time_evaluation.py", "score_neural.py"):
        source = root / ("experiments/scripts" if name.startswith("run_") else "models/evaluation") / name
        copy_file(source, work / "scripts" / name)
    copy_file(root / FIXED_FILES[0], work / "configs/imitate_transformer.yaml")
    copy_file(root / "utils/scripts/make_figures.py", work / "utils/scripts/make_figures.py")
    for file in (root / "experiments/results/aggregated").glob("*.csv"):
        copy_file(file, work / "experiments/results/aggregated" / file.name)


def run(command: list[str], work: Path, dry_run: bool) -> None:
    display = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
    print(f"$ {display}", flush=True)
    if not dry_run:
        subprocess.run(command, cwd=work, check=True)


def prepare_checkpoints(root: Path, work: Path) -> None:
    run_dir = work / "experiments/imitation"
    for seed in (0, 1):
        source = root / f"models/weights/imit_M_s{seed}"
        for file in source.iterdir():
            if file.is_file():
                copy_file(file, run_dir / f"models/imit_M_s{seed}" / file.name)
    source = root / "experiments/results/raw/imitation/analysis/discovery_metrics.csv"
    destination = run_dir / "analysis/discovery_metrics.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        rows = list(reader)
    # The archived per-run flags used an earlier coverage threshold.
    for row in rows:
        discovered = float(row["D"]) > 0
        row["discovery"] = str(discovered)
        row["useful_discovery"] = str(discovered and float(row["S"]) > 0 and float(row["S_lo"]) > 0)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def check_test_time(work: Path) -> Path:
    runs = sorted((work / "experiments").glob("test_time__*"))
    if not runs:
        raise ValueError("No test-time output directory was created.")
    result = runs[-1]
    missing = []
    for tau in TAUS:
        name = f"bon_s0_t{tau:g}"
        score = result / "runs" / name / "discovery_metrics.csv"
        if not score.is_file() or score.stat().st_size == 0:
            missing.append(name)
            continue
        with score.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        pairs = {(row.get("n"), row.get("N")) for row in rows}
        expected = {(str(n), str(k)) for n in (6, 8, 12) for k in (1, 2, 4, 8, 16, 32, 64, 128)}
        if not expected.issubset(pairs):
            missing.append(name)
            continue
        # The original queue may have scored a run before its export was copied.
        copy_file(score, result / "exports" / f"{name}_discovery_metrics.csv")
    if missing:
        raise ValueError("Incomplete test-time jobs: " + ", ".join(missing)
                         + f". Inspect logs in {result} and rerun reproduce to resume.")
    return result


def prepare_plot_tables(work: Path, test_time: Path | None) -> None:
    """Adapt fresh scores to the columns used by the paper plotting script."""
    import pandas as pd

    tables = work / "experiments/results/aggregated"
    metrics = ["V", "V_lo", "V_hi", "D", "D_lo", "D_hi", "U", "U_lo", "U_hi",
               "S", "S_lo", "S_hi", "T", "R", "R_star", "benchmark", "best_expert",
               "depth", "inputs"]
    imitation = pd.read_csv(work / "experiments/imitation/analysis/discovery_metrics.csv")
    imitation["seed"] = imitation["run"].str.extract(r"_s(\d+)$").astype(int)
    imitation = imitation.rename(columns={"set": "test_set"})
    imitation[["seed", "test_set", "n", "split", *metrics]].to_csv(
        tables / "exp1_metrics_per_seed.csv", index=False)

    if test_time is None:
        return
    combined = pd.read_csv(test_time / "analysis/exp23_all_metrics.csv")
    combined["test_set"] = combined["set_name"]
    combined["experiment"] = combined["N"].map(lambda n: "exp3_temperature" if n == 1 else "exp2_best_of_N")
    combined["tau0_note"] = combined["tau"].map(lambda tau: "greedy imitation" if tau == 0 else "")
    columns = ["experiment", "test_set", "n", "split", "tau", "N", *metrics, "seed", "tau0_note"]
    combined[columns].to_csv(tables / "exp23_metrics_all.csv", index=False)
    combined.loc[combined["N"] == 1, [c for c in columns if c not in ("experiment", "N")]].to_csv(
        tables / "exp3_temperature.csv", index=False)
    combined.loc[combined["N"] > 1, [c for c in columns if c != "experiment"]].to_csv(
        tables / "exp2_best_of_N.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce the three sorting experiments.")
    parser.add_argument("--repo-root", type=Path, help="Repository root if installed outside the checkout")
    parser.add_argument("--work-dir", type=Path, help="Output directory (default: <repo>/.reproduction)")
    parser.add_argument("--skip-training", "--use-checkpoints", action="store_true",
                        help="Use the included imitation checkpoints and their saved scores")
    parser.add_argument("--skip-test-time", action="store_true", help="Skip temperature and best-of-N evaluation")
    parser.add_argument("--skip-plots", action="store_true", help="Skip figures from the saved paper tables")
    parser.add_argument("--batch", type=int, default=128, help="Test-time sampling batch size")
    parser.add_argument("--workers", type=int, default=2, help="CPU workers for test-time scoring")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without writing files or running experiments")
    args = parser.parse_args()
    if args.batch < 1 or args.workers < 1:
        parser.error("--batch and --workers must be positive")
    try:
        root = find_repo(args.repo_root)
        work = args.work_dir.expanduser().resolve() if args.work_dir else root / ".reproduction"
        files = source_files(root, args.skip_training)
        digest = fingerprint(root, files)
        prepare_workspace(root, work, "saved" if args.skip_training else "train", digest, args.batch, args.dry_run)
        print(f"Working directory: {work}", flush=True)
        print("Staging the existing scripts and paper tables.", flush=True)
        if not args.dry_run:
            stage_scripts(root, work)

        python = sys.executable
        imitation = work / "experiments/imitation"
        if args.skip_training:
            print("Using the included imitation checkpoints and saved scores.", flush=True)
            if not args.dry_run:
                prepare_checkpoints(root, work)
        else:
            for seed in (0, 1):
                model = imitation / f"models/imit_M_s{seed}"
                run([python, str(work / "neural/sd_neural.py"), "imitate",
                     "--config", str(work / "configs/imitate_transformer.yaml"),
                     "--out", str(model), "--override", f"seed={seed}"], work, args.dry_run)
                if not args.dry_run and not (model / "eval_final.json").is_file():
                    raise ValueError(f"Imitation evaluation is missing: {model}")
            metrics = imitation / "analysis/discovery_metrics.csv"
            if args.dry_run or not metrics.is_file():
                if not args.dry_run:
                    metrics.parent.mkdir(parents=True, exist_ok=True)
                run([python, "-m", "sortenv.discovery_metrics",
                     str(imitation / "models/imit_M_s0"), str(imitation / "models/imit_M_s1"),
                     "--out", str(metrics), "--gamma", "1e-9"], work, args.dry_run)

        test_time = None
        if not args.skip_test_time:
            command = [python, str(work / "scripts/run_test_time_evaluation.py"),
                       "--seeds", "0", "--samples", "128", "--batch", str(args.batch),
                       "--workers", str(args.workers), "--taus", *map(str, TAUS)]
            run(command, work, args.dry_run)
            if not args.dry_run:
                test_time = check_test_time(work)
            run([python, str(work / "scripts/run_test_time_evaluation.py"), "--aggregate-only"],
                work, args.dry_run)

        if not args.skip_plots:
            if not args.dry_run:
                prepare_plot_tables(work, test_time)
            run([python, str(work / "utils/scripts/make_figures.py")], work, args.dry_run)
        if not args.dry_run:
            print(f"Results are in {work / 'experiments'}.", flush=True)
        return 0
    except (ValueError, OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        print(f"Reproduction stopped: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Run the same command to resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

