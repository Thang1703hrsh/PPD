"""Copies finished runs to the Hugging Face Hub, one repository per pair and one folder per run.

Uploads happen in a thread and never stop the training. What could not be sent is tried again by the next start of
`run.py run` and by `run.py push`. The token comes from HF_TOKEN or from `huggingface-cli login`.
"""
import json
import os
import queue
import shutil
import threading
import time

from runner.models import STORE

TITLES = {"gpt2_340m": "GPT2-340M", "gpt2_1.5b": "GPT2-1.5B", "tinyllama_1.1b": "TinyLLaMA-1.1B", "opt_2.7b": "OPT-2.7B",
          "analysis": "analysis"}
PRIVATE_FILES = ["state.pt", "*.part", "epoch*_step*/*"]  # optimizer states and unfinished files
WEIGHTS = ["*.safetensors", "*.bin", "*.pt"]
KEPT = ("ppd", "base", "impact", "sft")  # weights that the analyses read from this machine


def enabled():
    return os.environ.get("HF_UPLOAD", "1") != "0"


def owner(api):
    return os.environ.get("HF_OWNER") or api.whoami()["name"]


def repository(api, name):
    prefix = os.environ.get("HF_PREFIX", "PPD")
    pair = name.split("/")[0]
    return f"{owner(api)}/{prefix}-{TITLES.get(pair, pair)}"


def marker(name):
    return STORE / "hub" / f"{name.replace('/', '__')}.json"


def finished_runs():
    root = STORE / "runs"
    for path in sorted(root.rglob("result.json")):
        name = path.parent.relative_to(root).as_posix()
        if ".old" not in name:
            yield name


def pending():
    """Finished runs that the Hub does not have in this state."""
    for name in finished_runs():
        sent, result = marker(name), STORE / "runs" / name / "result.json"
        if not sent.exists() or sent.stat().st_mtime < result.stat().st_mtime:
            yield name


class Uploader:
    """`weights` is all, final (none of the tuning runs) or none. Logs and scores are always sent."""

    def __init__(self, weights=None, private=None, free_disk=False):
        from huggingface_hub import HfApi

        self.api, self.queue, self.made = HfApi(), queue.Queue(), set()
        self.weights = weights or os.environ.get("HF_WEIGHTS", "all")
        self.private = os.environ.get("HF_PRIVATE", "1") != "0" if private is None else private
        self.free_disk, self.failed = free_disk, set()
        owner(self.api)  # fails here, and not after the first run, when there is no valid token
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def add(self, name):
        self.queue.put(name)

    def work(self):
        while True:
            name = self.queue.get()
            try:
                self.push(name)
                self.failed.discard(name)
            except Exception as error:
                self.failed.add(name)
                self.note(f"{name}: {type(error).__name__}: {str(error)[:500]}")
            finally:
                self.queue.task_done()

    def note(self, text):
        path = STORE / "hub" / "errors.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")
        print(f"upload problem, see {path}: {text[:200]}", flush=True)

    def repository(self, name):
        repo = repository(self.api, name)
        if repo not in self.made:
            self.api.create_repo(repo, private=self.private, exist_ok=True)
            self.made.add(repo)
        return repo

    def push(self, name, attempts=3):
        folder, inside = STORE / "runs" / name, name.split("/", 1)[1]
        skipped = self.weights == "none" or self.weights == "final" and inside.startswith("tune")
        for attempt in range(attempts):
            try:
                self.api.upload_folder(repo_id=self.repository(name), folder_path=folder, path_in_repo=inside,
                                       commit_message=inside, ignore_patterns=PRIVATE_FILES + (WEIGHTS if skipped else []))
                break
            except Exception:
                if attempt + 1 == attempts:
                    raise
                time.sleep(60 * (attempt + 1))
        marker(name).parent.mkdir(parents=True, exist_ok=True)
        marker(name).write_text(json.dumps({"weights": not skipped, "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
        if self.free_disk and not skipped:
            self.remove_weights(name)

    def remove_weights(self, name):
        """Only of tuning runs and ablations, which no later step reads."""
        pair, stage, *label = name.split("/")
        if stage.startswith("tune") or stage == "ablation" and label[0].rsplit("_s", 1)[0] not in KEPT:
            for path in (STORE / "runs" / name / "best").glob("*.safetensors"):
                path.unlink()

    def push_tables(self):
        """The tables and one page per repository."""
        from runner import report

        folder = report.write()
        for pair, card in report.cards().items():
            repo = self.repository(f"{pair}/x")
            self.api.upload_file(repo_id=repo, path_or_fileobj=card.encode(), path_in_repo="README.md", commit_message="Update the overview")
        self.api.upload_folder(repo_id=self.repository("analysis/x"), folder_path=folder, path_in_repo="tables", commit_message="Update the tables")

    def finish(self):
        """Wait for the queue, then send the tables."""
        self.queue.join()
        try:
            self.push_tables()
        except Exception as error:
            self.note(f"tables: {type(error).__name__}: {str(error)[:500]}")
        return sorted(self.failed)


def reset_marker(name):
    marker(name).unlink(missing_ok=True)


def space():
    """Free disk space in GB at the store."""
    STORE.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(STORE).free / 1e9
