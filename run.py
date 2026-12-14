"""Runs the experiments of the paper on one server. See README.md.

    python run.py prepare            download the models and copy the data
    python run.py check              a short version of every kind of run
    python run.py run                everything, or the suites that are named
    python run.py status             what is running, finished and failed
    python run.py table              write store/tables
    python run.py push               send to the Hub what is missing there
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from runner import hub, original, report, suites
from runner.models import MODELS, STORE, prepare
from runner.scheduler import RUNS, Scheduler, log, read


def visible_gpus(choice):
    choice = choice or os.environ.get("CUDA_VISIBLE_DEVICES")
    if choice:
        return [x.strip() for x in choice.split(",") if x.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
    except FileNotFoundError:
        raise SystemExit("nvidia-smi was not found, so there is no GPU to use")
    return out.stdout.split()


def lock():
    """Only one scheduler may use a store. The lock ends with the process."""
    import fcntl

    STORE.mkdir(parents=True, exist_ok=True)
    handle = (STORE / "run.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"another `run.py run` or `run.py check` uses {STORE}")
    return handle


def needed(names):
    return list(dict.fromkeys(model for name in names for model in suites.NEEDS[name]))


def uploader(args):
    if args.no_upload or not hub.enabled():
        return None
    try:
        return hub.Uploader(args.weights, free_disk=args.free_disk)
    except Exception as error:
        raise SystemExit(f"no access to the Hugging Face Hub ({type(error).__name__}). Set HF_TOKEN to a token with "
                         "write access, or use --no-upload and `python run.py push` later.")


def run_command(args):
    every = suites.suites(tuple(args.seeds), tuple(args.table3_seeds), tuple(args.ablation_seeds))
    names = args.suites or list(every)
    handle, gpus, sender = lock(), visible_gpus(args.gpus), uploader(args)
    prepare(needed(names))
    log(f"suites {', '.join(names)} on GPU {', '.join(gpus)}, {hub.space():.0f} GB free at {STORE}")
    if sender:
        for name in hub.pending():  # what an earlier start could not send
            if not name.startswith("check/"):
                sender.add(name)
    scheduler = Scheduler({name: every[name] for name in names}, gpus, share=1 / args.per_gpu,
                          on_finish=sender.add if sender else lambda name: None, on_stage=lambda suite: report.write())
    failed = scheduler.run()
    report.write()
    if sender:
        log("waiting for the last uploads")
        unsent = sender.finish()
        log(f"{len(unsent)} runs could not be sent, `python run.py push` tries them again" if unsent else "all runs are on the Hub")
    handle.close()
    sys.exit(bool(failed))


def check_suite(names):
    """A few steps of every kind of run, on a few examples."""
    small = dict(max_steps=6, train_limit=96, dev_limit=8, calibration=64, eval_batch=64, final_dev_seeds=1, test=False)
    folder = STORE / "data/check/dolly"
    folder.mkdir(parents=True, exist_ok=True)
    for name, count in (("train", 32), ("dev", 16)):
        with (STORE / f"data/dolly/{name}.jsonl").open(encoding="utf-8") as f:
            lines = [next(f) for _ in range(count)]
        (folder / f"{name}.jsonl").write_text("".join(lines), encoding="utf-8")
    pairs = {"tinyllama": ["tinyllama_1.1b"], "opt": ["opt_2.7b"], "ablation": ["gpt2_340m"]}
    for pair in dict.fromkeys(pair for name in names for pair in pairs.get(name, ())):
        settings = {"base": {"method": "base"}, "ppd": {"method": "ppd"}, "impact": {"method": "impact"},
                    "sft": {"method": "sft"}, "first": {"method": "ppd", "unknown": "first"},
                    "lora": {"method": "ppd", "lora": 64, "lr": 1e-3}}
        if pair == "gpt2_340m":
            settings.update({label: options for label, options in suites.ablation_settings()["selection"].items()},
                            full={"method": "ppd", "scope": "full"}, ridge={"method": "ppd", "projection": "ridge"})
        one = suites.stage(pair, "check", settings, seeds=(10,), together=6, **small)
        runs = {label: {f"check/{name}": cfg for name, cfg in own.items()} for label, own in one["runs"].items()}
        yield {**one, "name": f"check/{one['name']}", "runs": runs}
    steps = [per_batch for name, per_batch in (("table3", False), ("table3_perbatch", True)) if name in names]
    if steps:
        tiny = dict(data="data/check/dolly", epochs=1, test=False, log_interval=1)
        projector = None
        for step in (original.pretraining(**tiny), *(original.stage((10,), per_batch, **tiny) for per_batch in steps)):
            runs = {label: {f"check/{name}": cfg for name, cfg in own.items()} for label, own in step["runs"].items()}
            if projector:
                for own in runs.values():
                    for cfg in own.values():
                        cfg["projector"] = projector
            yield {**step, "name": f"check/{step['name']}", "runs": runs}
            projector = f"runs/check/{original.PAIR}/table3_pretraining/ResidualKD_s10/projector_best.pt"


def check_command(args):
    names = args.suites or ["tinyllama", "opt", "ablation", "table3", "table3_perbatch"]
    handle, gpus = lock(), visible_gpus(args.gpus)
    prepare(needed(names))
    shutil.rmtree(RUNS / "check", ignore_errors=True)  # a check always tests the present code
    began = time.time()
    failed = Scheduler({"check": (check_suite(names), ())}, gpus, share=1 / args.per_gpu).run()
    sender = uploader(args)
    if sender:
        sender.weights = "none"
        done = [name for name in hub.finished_runs() if name.startswith("check/")]
        try:
            sender.push(done[0], attempts=1)
            log("a test upload has worked")
        except Exception as error:
            log(f"the test upload has failed: {type(error).__name__}: {str(error)[:300]}")
            failed.append("upload")
    log(f"check {'found problems, see train.log in ' + str(RUNS / 'check') if failed else 'passed'} "
        f"after {(time.time() - began) / 60:.0f} min")
    handle.close()
    sys.exit(bool(failed))


def status_command(args):
    state = read(STORE / "state.json")
    if state is None:
        raise SystemExit("nothing has been started yet")
    age = time.time() - state["time"]
    print("running" if age < 60 else f"not running, last seen {age / 3600:.1f} h ago")
    for job in state["running"] if age < 60 else []:
        for name in job["runs"]:
            if (RUNS / name / "result.json").exists():
                continue
            path = RUNS / name / "train.log"
            lines = [x for x in path.read_text(encoding="utf-8", errors="ignore")[-4000:].splitlines() if x.strip()] if path.exists() else []
            print(f"GPU {job['gpu']}  {name} ({job['minutes']} min)" + (f"\n       {lines[-1][:180]}" if lines else "  waiting"))
    print(f"\n{'suite':<16} {'stage':<36} finished")
    for name, suite in state["suites"].items():
        where = suite["error"] or ("done" if suite["done"] else suite["stage"] or "waits for other suites")
        print(f"{name:<16} {where:<36} {suite['finished']}/{suite['total']}" + (f"  failed: {', '.join(suite['failed'])}" if suite["failed"] else ""))
    if hub.enabled():
        print(f"\n{sum(1 for _ in hub.pending())} finished runs are not on the Hub yet. {hub.space():.0f} GB free.")


def table_command(args):
    folder = report.write()
    print((folder / "tables.md").read_text(encoding="utf-8"))
    print(f"written to {folder}")


def push_command(args):
    sender = uploader(argparse.Namespace(no_upload=False, weights=args.weights, free_disk=args.free_disk))
    if sender is None:
        raise SystemExit("HF_UPLOAD=0 turns uploads off")
    if args.again:
        for name in hub.finished_runs():
            hub.reset_marker(name)
    names = [name for name in hub.pending() if not name.startswith("check/")]
    print(f"{len(names)} runs to send", flush=True)
    for name in names:
        sender.add(name)
    unsent = sender.finish()
    print(f"not sent: {', '.join(unsent)}" if unsent else "everything is on the Hub")
    sys.exit(bool(unsent))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    known = list(suites.NEEDS)
    sharing = argparse.ArgumentParser(add_help=False)
    sharing.add_argument("--gpus", help="GPU numbers such as 0,1. The default is every GPU")
    sharing.add_argument("--per-gpu", type=int, default=2, help="runs of Table 3 that share a GPU")
    sharing.add_argument("--no-upload", action="store_true", help="do not send anything to the Hub")
    sending = argparse.ArgumentParser(add_help=False)
    sending.add_argument("--weights", choices=("all", "final", "none"), help="which weights are sent: all of them, those "
                         "of all runs but the tuning runs, or none. Logs and scores are always sent")
    sending.add_argument("--free-disk", action="store_true", help="delete local weights of tuning and ablation runs once they are sent")
    p = sub.add_parser("prepare")
    p.add_argument("suites", nargs="*", metavar="SUITE", help=f"from {', '.join(known)}. The default is all")
    p = sub.add_parser("check", parents=[sharing, sending])
    p.add_argument("suites", nargs="*", metavar="SUITE", help="from tinyllama, opt, ablation, table3, table3_perbatch")
    p = sub.add_parser("run", parents=[sharing, sending])
    p.add_argument("suites", nargs="*", metavar="SUITE", help=f"from {', '.join(known)}, the first has priority")
    p.add_argument("--seeds", type=int, nargs="+", default=list(suites.SEEDS), help="training seeds")
    p.add_argument("--table3-seeds", type=int, nargs="+", default=[10], help="training seeds of Table 3")
    p.add_argument("--ablation-seeds", type=int, nargs="+", default=[10], help="training seeds of the ablation")
    sub.add_parser("status")
    sub.add_parser("table")
    p = sub.add_parser("push", parents=[sending])
    p.add_argument("--again", action="store_true", help="also send runs that are already there")
    args = parser.parse_args()
    for name in getattr(args, "suites", []):
        if name not in known:
            parser.error(f"unknown suite {name}, choose from {', '.join(known)}")
    if args.command == "prepare":
        prepare(needed(args.suites or known))
        print(f"ready in {STORE}, {hub.space():.0f} GB free")
        return
    {"run": run_command, "check": check_command, "status": status_command, "table": table_command, "push": push_command}[args.command](args)


if __name__ == "__main__":
    main()
