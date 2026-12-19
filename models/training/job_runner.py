"""Run a queue of sd_neural.py jobs on one or more GPUs within a session time budget.

Used by the Kaggle notebook (models/training/train_transformer.ipynb) and usable locally:

    from job_runner import Job, run_queue
    run_queue(jobs, runs_dir, exports_dir, gpus=[0, 1], budget_hours=11.3)

Behaviour
* A job starts when its dependencies are done and a GPU is free (one job per GPU).
* Jobs whose run directory is already finished are skipped (their export is created if missing);
  unfinished run directories are RESUMED by sd_neural.py.
* As soon as a job finishes, its run directory is zipped into exports/<name>.zip
  (without the optimizer checkpoint and the regenerable dataset cache), the on_export
  callback is called (e.g. to push the zip to a Kaggle dataset), and, if score=True,
  scoring starts in a background CPU process; its CSV is copied to exports/ and the zip
  is refreshed when it ends.
* When the budget is nearly used up, running jobs receive SIGTERM: sd_neural.py saves a
  checkpoint and exits with code 3; the next session resumes them. No new job is started
  when less than min_start_minutes remain.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ENV_DIR = HERE.parent
EXCLUDE_FROM_EXPORT = {"dataset.npz", "ckpt_last.pt"}


@dataclass
class Job:
    name: str
    command: str                       # imitate | rl | bestofn | smoke
    config: Optional[str] = None       # path relative to the sorting env dir, or absolute
    overrides: List[str] = field(default_factory=list)
    deps: List[str] = field(default_factory=list)
    score: bool = True                 # run scripts/score_neural.py after training
    score_tags: List[str] = field(default_factory=lambda: ["final"])
    scorer: str = "legacy"             # legacy: scripts/score_neural.py; discovery: sortenv.discovery_metrics
    score_args: List[str] = field(default_factory=list)   # extra arguments for the discovery scorer

    @property
    def score_file(self) -> str:
        return "discovery_metrics.csv" if self.scorer == "discovery" else "scores.csv"

    def argv(self, runs_dir: Path, script: Path) -> List[str]:
        a = [sys.executable, "-u", str(script), self.command, "--out", str(runs_dir / self.name)]
        if self.config:
            a += ["--config", str(self.config if Path(self.config).is_absolute() else ENV_DIR / self.config)]
        if self.overrides:
            a += ["--override", *self.overrides]
        return a


def run_status(run_dir: Path) -> str:
    f = run_dir / "status.json"
    if not f.exists():
        return "new" if not run_dir.exists() else "started"
    try:
        return json.loads(f.read_text()).get("phase", "started")
    except Exception:
        return "started"


def export_run(run_dir: Path, exports_dir: Path) -> Path:
    exports_dir.mkdir(parents=True, exist_ok=True)
    dst = exports_dir / f"{run_dir.name}.zip"
    tmp = exports_dir / f".{run_dir.name}.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run_dir.rglob("*")):
            if p.is_file() and p.name not in EXCLUDE_FROM_EXPORT and not p.name.endswith(".tmp"):
                z.write(p, Path(run_dir.name) / p.relative_to(run_dir))
    os.replace(tmp, dst)
    return dst


def _log(msg: str, logfile: Optional[Path]):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if logfile:
        with open(logfile, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def run_queue(jobs: List[Job], runs_dir, exports_dir, gpus: List[int] = (0,), budget_hours: float = 11.3,
              t_start: Optional[float] = None, min_start_minutes: float = 20, stop_grace_minutes: float = 6,
              score_workers: int = 2, max_scorers: int = 1, poll_seconds: float = 20,
              on_export: Optional[Callable[[Path], None]] = None, script: Optional[Path] = None,
              logfile: Optional[Path] = None) -> Dict[str, str]:
    """Run the queue; returns {job name: final state} (done / interrupted / failed / skipped / pending)."""
    runs_dir, exports_dir = Path(runs_dir), Path(exports_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    script = Path(script) if script else HERE / "sd_neural.py"
    t_start = t_start or time.time()
    deadline = t_start + budget_hours * 3600
    names = [j.name for j in jobs]
    assert len(set(names)) == len(names), "job names must be unique"
    by_name = {j.name: j for j in jobs}
    state: Dict[str, str] = {}
    for j in jobs:
        if run_status(runs_dir / j.name) == "done":
            state[j.name] = "done"
            if not (exports_dir / f"{j.name}.zip").exists():
                export_run(runs_dir / j.name, exports_dir)
                _log(f"{j.name}: already finished; exported", logfile)
            else:
                _log(f"{j.name}: already finished", logfile)
        else:
            state[j.name] = "pending"
    running: Dict[int, tuple] = {}            # gpu -> (job, Popen, t0)
    scorers: List[tuple] = []                 # (job, Popen)
    score_queue: List[Job] = [j for j in jobs if state[j.name] == "done" and j.score
                              and not (runs_dir / j.name / j.score_file).exists()]
    stopping = False

    def remaining() -> float:
        return deadline - time.time()

    def start_scorer(j: Job):
        out = runs_dir / j.name / j.score_file
        if j.scorer == "discovery":
            argv = [sys.executable, "-m", "sortenv.discovery_metrics", str(runs_dir / j.name), *j.score_args,
                    "--out", str(out), "--workers", str(score_workers)]
        elif j.command == "bestofn":
            argv = [sys.executable, str(ENV_DIR / "scripts" / "score_neural.py"), str(runs_dir / j.name),
                    "--bestofn", "--out", str(out)]
        else:
            argv = [sys.executable, str(ENV_DIR / "scripts" / "score_neural.py"), str(runs_dir / j.name),
                    "--out", str(out), "--workers", str(score_workers), "--tags", *j.score_tags]
        logf = open(runs_dir / j.name / "score.log", "a")
        scorers.append((j, subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT, cwd=str(ENV_DIR))))
        _log(f"{j.name}: scoring started (CPU)", logfile)

    while True:
        # ---- collect finished training jobs
        for gpu, (j, p, t0) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            del running[gpu]
            mins = (time.time() - t0) / 60
            if rc == 0 and run_status(runs_dir / j.name) == "done":
                state[j.name] = "done"
                z = export_run(runs_dir / j.name, exports_dir)
                _log(f"{j.name}: DONE on GPU {gpu} after {mins:.0f} min -> exported {z.name}", logfile)
                if on_export:
                    try:
                        on_export(z)
                    except Exception as e:  # never let a failed upload stop training
                        _log(f"{j.name}: on_export failed: {e!r}", logfile)
                if j.score:
                    score_queue.append(j)
            elif rc == 3:
                state[j.name] = "interrupted"
                _log(f"{j.name}: interrupted on GPU {gpu} after {mins:.0f} min (checkpoint saved; resumes next "
                     f"session)", logfile)
            else:
                state[j.name] = "failed"
                _log(f"{j.name}: FAILED (exit {rc}); see {runs_dir / j.name / 'console.log'}", logfile)
                for k in jobs:                 # dependents cannot run
                    if j.name in k.deps and state[k.name] == "pending":
                        state[k.name] = "skipped"
        # ---- collect finished scorers
        for item in list(scorers):
            j, p = item
            if p.poll() is not None:
                scorers.remove(item)
                f = runs_dir / j.name / j.score_file
                if p.returncode == 0 and f.exists():
                    dst = f"{j.name}_{f.stem}.csv"
                    shutil.copy(f, exports_dir / dst)
                    z = export_run(runs_dir / j.name, exports_dir)
                    _log(f"{j.name}: scored -> exports/{dst} (zip refreshed)", logfile)
                    if on_export:
                        try:
                            on_export(z)
                        except Exception as e:
                            _log(f"{j.name}: on_export failed: {e!r}", logfile)
                else:
                    _log(f"{j.name}: scoring failed (exit {p.returncode}); see score.log", logfile)
        while score_queue and len(scorers) < max_scorers and not stopping:
            start_scorer(score_queue.pop(0))
        # ---- budget
        if not stopping and remaining() < stop_grace_minutes * 60:
            stopping = True
            _log("time budget reached: asking running jobs to checkpoint and stop", logfile)
            for gpu, (j, p, t0) in running.items():
                p.send_signal(signal.SIGTERM)
            for j, p in scorers:
                p.terminate()
        # ---- start new jobs
        if not stopping and remaining() > min_start_minutes * 60:
            for gpu in gpus:
                if gpu in running:
                    continue
                ready = [j for j in jobs if state[j.name] == "pending"
                         and all(state.get(d) == "done" for d in j.deps)]
                if not ready:
                    break
                j = ready[0]
                (runs_dir / j.name).mkdir(parents=True, exist_ok=True)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"}
                logf = open(runs_dir / j.name / "console.log", "a")
                p = subprocess.Popen(j.argv(runs_dir, script), stdout=logf, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(ENV_DIR))
                running[gpu] = (j, p, time.time())
                state[j.name] = "running"
                _log(f"{j.name}: started on GPU {gpu} ({run_status(runs_dir / j.name)}; "
                     f"{remaining() / 3600:.1f} h left)", logfile)
        # ---- finished?
        waiting = [n for n, s in state.items() if s == "pending"
                   and all(state.get(d) == "done" for d in by_name[n].deps)]
        if not running and not scorers and (not waiting or stopping or remaining() <= min_start_minutes * 60) \
                and not (score_queue and not stopping):
            break
        if stopping and running and remaining() < -60 * stop_grace_minutes:
            for gpu, (j, p, t0) in running.items():
                p.kill()
        time.sleep(poll_seconds)
    for n, s in state.items():
        if s == "running":
            state[n] = "interrupted"
    _log("queue finished: " + ", ".join(f"{n}={s}" for n, s in state.items()), logfile)
    return state
