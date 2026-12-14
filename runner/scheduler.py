"""Runs the suites on several GPUs.

Each GPU takes the first waiting job of the first suite that has one. A job is a process with a few runs. When all
runs of a stage have ended, the suite gets their scores and yields its next stage. Everything that is known about a
run is in its folder, so the scheduler can be stopped at any time and started again with the same command.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from runner.models import ROOT, STORE
from runner.suites import scores

RUNS = STORE / "runs"
ATTEMPTS = 2


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def finished(name):
    return (RUNS / name / "result.json").exists()


def log(message):
    print(time.strftime("[%m-%d %H:%M:%S] ") + message, flush=True)


def set_aside(name, cfg):
    """A folder with other settings under the same name is renamed, so its results are neither used nor lost."""
    folder = RUNS / name
    known = read(folder / "settings.json")
    if known is None or known == json.loads(json.dumps(cfg)):
        return
    k = 1
    while (target := folder.with_name(f"{folder.name}.old{k}")).exists():
        k += 1
    folder.rename(target)
    log(f"{name} was made with other settings and is now {target.name}")


class Suite:
    def __init__(self, name, steps, after=()):
        self.name, self.steps, self.after = name, steps, after
        self.stage, self.waiting, self.attempts, self.reports = None, [], {}, []
        self.started = self.done = False
        self.error = None

    def advance(self, rows=None):
        """Get the next stage and split its open runs into jobs."""
        self.started = True
        try:
            self.stage = self.steps.send(rows)
        except StopIteration:
            self.stage, self.done = None, True
            return
        except Exception as error:  # for example when no setting could be trained
            self.stage, self.done, self.error = None, True, str(error)
            return
        open_runs = []
        for runs in self.stage["runs"].values():
            for name, cfg in runs.items():
                set_aside(name, cfg)
                if not finished(name):
                    open_runs.append((name, cfg))
        size = self.stage["together"]
        self.waiting = [open_runs[a:a + size] for a in range(0, len(open_runs), size)]

    def names(self):
        return [name for runs in self.stage["runs"].values() for name in runs] if self.stage else []

    def rows(self):
        """Scores of the stage for the generator and for the report."""
        rows = {}
        for label, runs in self.stage["runs"].items():
            results = [read(RUNS / name / "result.json") for name in runs]
            failed = [name for name, result in zip(runs, results) if result is None]
            rows[label] = {"error": f"failed: {', '.join(failed)}"} if failed else scores(results)
        return rows


class Scheduler:
    def __init__(self, suites, gpus, share=None, on_finish=lambda name: None, on_stage=lambda suite: None, poll=3):
        """`share` replaces the part of a GPU that a run of Table 3 takes."""
        self.suites = [Suite(name, steps, after) for name, (steps, after) in suites.items()]
        self.gpus, self.share, self.poll = list(gpus), share, poll
        self.on_finish, self.on_stage = on_finish, on_stage
        self.running, self.seen, self.count = [], set(), 0

    # What a process needs ------------------------------------------------------------------------------

    def spawn(self, gpu, runs):
        self.count += 1
        spec = STORE / "queue" / f"{os.getpid()}_{self.count}.json"
        spec.parent.mkdir(parents=True, exist_ok=True)
        spec.write_text(json.dumps(runs))
        env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "true", **os.environ,
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu), "STORE": str(STORE), "PYTHONPATH": str(ROOT)}
        output = spec.with_suffix(".log").open("w")  # only what comes before the first run
        return subprocess.Popen([sys.executable, "-m", "runner.worker", str(spec)], env=env, cwd=ROOT, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)

    # The loop ------------------------------------------------------------------------------------------

    def free(self, gpu):
        return 1 - sum(job["share"] for job in self.running if job["gpu"] == gpu)

    def collect(self):
        """Report finished runs, and queue the runs of ended processes again that have no result."""
        for job in list(self.running):
            ended = job["process"].poll() is not None
            for name, _ in job["runs"]:
                if name not in self.seen and finished(name):
                    self.seen.add(name)
                    result = read(RUNS / name / "result.json", {})
                    score = " ".join(f"{k} {result[k]['avg']:.2f}" for k in ("dev", "test") if "avg" in result.get(k, {}))
                    log(f"finished {name} in {result.get('seconds', 0) / 60:.0f} min {score}")
                    self.on_finish(name)
            if not ended:
                continue
            self.running.remove(job)
            suite = job["suite"]
            for name, cfg in job["runs"]:
                if finished(name):
                    continue
                tries = suite.attempts[name] = suite.attempts.get(name, 0) + 1
                error = RUNS / name / "error.txt"
                reason = error.read_text().splitlines()[0] if error.exists() else f"exit code {job['process'].returncode}"
                log(f"{'repeat' if tries < ATTEMPTS else 'FAILED'} {name}: {reason}")
                if tries < ATTEMPTS:
                    suite.waiting.append([(name, cfg)])

    def advance(self):
        done = {suite.name for suite in self.suites if suite.done}
        present = {suite.name for suite in self.suites}
        for suite in self.suites:
            if not suite.started and all(name in done or name not in present for name in suite.after):
                suite.advance()
            while suite.stage and not suite.waiting and not any(job["suite"] is suite for job in self.running):
                rows = suite.rows()
                suite.reports.append({"stage": suite.stage["name"], "rows": rows})
                folder = STORE / "reports"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{suite.name}.json").write_text(json.dumps(suite.reports, indent=1))
                log(f"stage {suite.stage['name']} is complete")
                for label, row in rows.items():
                    log(f"    {label:<24} " + "  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{v}" for k, v in row.items()))
                self.on_stage(suite)
                suite.advance(rows)
                if suite.error:
                    log(f"suite {suite.name} stops: {suite.error}")

    def start(self):
        for gpu in self.gpus:
            for suite in self.suites:
                while suite.waiting:
                    share = suite.stage.get("share", 1.)
                    share = share if self.share is None or share == 1 else self.share
                    if self.free(gpu) < share - 1e-6:
                        break
                    runs = suite.waiting.pop(0)
                    self.running.append({"process": self.spawn(gpu, runs), "gpu": gpu, "share": share, "runs": runs,
                                         "suite": suite, "since": time.time()})
                    log(f"GPU {gpu} starts {', '.join(name for name, _ in runs)}")

    def write_state(self):
        now = time.time()
        state = {"pid": os.getpid(), "time": now, "running": [
            {"gpu": job["gpu"], "minutes": round((now - job["since"]) / 60), "runs": [name for name, _ in job["runs"]]}
            for job in self.running], "suites": {}}
        for suite in self.suites:
            names = suite.names()
            state["suites"][suite.name] = {
                "stage": suite.stage["name"] if suite.stage else None, "done": suite.done, "error": suite.error,
                "finished": sum(map(finished, names)), "total": len(names),
                "failed": [name for name, tries in suite.attempts.items() if tries >= ATTEMPTS]}
        part = STORE / "state.part"
        part.write_text(json.dumps(state, indent=1))
        part.replace(STORE / "state.json")

    def stop(self):
        """End the processes of this scheduler and what they have started."""
        for sign in (signal.SIGTERM, signal.SIGKILL):
            for job in self.running:
                if job["process"].poll() is None:
                    try:
                        os.killpg(job["process"].pid, sign)
                    except ProcessLookupError:
                        pass
            deadline = time.time() + 20
            while time.time() < deadline and any(job["process"].poll() is None for job in self.running):
                time.sleep(.2)

    def run(self):
        """Returns the names of the runs that failed."""
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
        try:
            while True:
                self.collect()
                self.advance()
                self.start()
                self.write_state()
                if not self.running and all(suite.done or not suite.started for suite in self.suites):
                    break
                time.sleep(self.poll)
        finally:
            self.stop()
        failed = [name for suite in self.suites for name, tries in suite.attempts.items()
                  if tries >= ATTEMPTS and not finished(name)]
        log(f"all suites have ended, {len(failed)} runs failed" + "".join(f"\n    {name}" for name in failed))
        return failed
