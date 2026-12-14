"""One process on one GPU. It takes a list of runs and works through them in order.

    python -m runner.worker jobs.json

Every run has a folder in store/runs. The output of the process goes to `train.log` there, and the presence of
`result.json` means that the run is finished. A run that fails leaves `error.txt`, and the others go on.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

from runner.models import ROOT, STORE, hub_name

sys.path[:0] = [str(ROOT / "trainer"), str(ROOT / "DSKDv2/code")]


def train(cfg, out, shared):
    import fast_distill

    cfg = fast_distill.Config(**cfg, out=out.as_posix(), student_name=hub_name(Path(cfg["student"]).name))
    return fast_distill.run(cfg, Path("bi") / f"{Path(cfg.teacher).name}.json", shared=shared)


def execute(name, cfg, shared):
    out = Path("runs") / name
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    if kind == "train":
        return train(cfg, out, shared)
    if kind == "original":
        from runner import original
        return original.run(cfg, out, shared)
    from runner import analysis
    return getattr(analysis, kind)(cfg, out, shared)


def free(shared):
    """After a failure nothing that the runs share can be trusted."""
    if "evaluator" in shared:
        evaluator = shared["evaluator"]
        (evaluator[1] if isinstance(evaluator, tuple) else evaluator).close()
    shared.clear()
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def main(path):
    jobs = json.loads(Path(path).read_text(encoding="utf-8"))
    os.chdir(STORE)  # all paths in the settings are relative, so results do not name this machine
    shared, failed = {}, 0
    for name, cfg in jobs:
        out = Path("runs") / name
        if (out / "result.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").unlink(missing_ok=True)
        (out / "settings.json").write_text(json.dumps(cfg, indent=1))
        log = os.open(out / "train.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(log, 1)
        os.dup2(log, 2)
        os.close(log)
        print(f"\n=== {name} {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
        began = time.time()
        try:
            result = execute(name, cfg, shared)
            if not (out / "result.json").exists():  # fast_distill writes its own
                part = out / "result.part"
                part.write_text(json.dumps({"seconds": round(time.time() - began), **result}, indent=1))
                part.replace(out / "result.json")
        except Exception as error:
            traceback.print_exc()
            (out / "error.txt").write_text(f"{type(error).__name__}: {error}"[:2000])
            failed += 1
            error = None
            free(shared)
    return failed


if __name__ == "__main__":
    sys.exit(min(main(sys.argv[1]), 100))
