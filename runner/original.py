"""Table 3: the published baselines with their own trainers, alone, with IMPACT and with PPD.

`table3.json` holds the options of `baselines/scripts/gptxl/*.sh`. Four things differ from the scripts, and
none of them changes the objective:

* one GPU per run. A script for two GPUs gets twice the gradient accumulation, so the batch is the same;
* the teacher is loaded with its adapter already merged;
* no gradient checkpointing;
* the development set is sampled in larger batches after each epoch, see `trainer/dev_score.py`.
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from runner.models import ROOT, STORE, hub_name

SETTINGS = json.loads((Path(__file__).parent / "table3.json").read_text(encoding="utf-8"))
PAIR, STUDENT, TEACHER = "gpt2_1.5b", "gpt2_xl", "teacher_7b"
BASELINES = ("DSKD", "DSKDv2", "ALM", "SRA", "E_SCOT", "ResidualKD")
DIVIDED = ("DSKD", "SRA", "E_SCOT", "ResidualKD")  # divide the alignment loss by the number of response tokens
PRETRAINING = "ResidualKD_pretrain"
PROJECTOR = f"runs/{PAIR}/table3_pretraining/ResidualKD_s10/projector_best.pt"
CHECKPOINT = re.compile(r"epoch(\d+)_step(\d+)_loss([\d.]+)_rougel([\d.]+)")
SHARE = .5  # part of a GPU that one run occupies, see --per-gpu of run.py


def variants(per_batch=False):
    """label: (entry of table3.json, options that differ from it).

    The scripts with IMPACT also change settings of the baseline itself, for example the KD rate. NAME_matched
    is the baseline with those settings, so the difference to NAME_IMPACT is the alignment loss alone.
    NAME_PPD is the script with IMPACT whose alignment loss is replaced, with the same weight and layers.

    `per_batch` gives NAME_IMPACT_perbatch and NAME_PPD_perbatch instead: the same two scripts, with the alignment
    loss at its full weight. See `build_alignment` in DSKDv2/code/ppd_plugin.py.
    """
    runs, result = SETTINGS["runs"], {}
    if per_batch:
        return {f"{name}_{loss}_perbatch": (f"{name}_IMPACT", {"alignment-per-batch": True, "alignment": loss.lower()})
                for name in DIVIDED for loss in ("IMPACT", "PPD")}
    for name in BASELINES:
        alone, aligned = runs[name]["options"], runs[f"{name}_IMPACT"]["options"]
        changed = {k: aligned[k] for k in alone if k != "criterion" and aligned[k] != alone[k]}
        result[name] = name, {}
        if changed:
            result[f"{name}_matched"] = name, changed
        result[f"{name}_IMPACT"] = f"{name}_IMPACT", {}
        result[f"{name}_PPD"] = f"{name}_IMPACT", {"alignment": "ppd"}
    return result


def pretraining(**common):
    """ResidualKD starts from a projector that is trained first."""
    cfg = {"kind": "original", "entry": PRETRAINING, "options": {}, "seed": 10, **common}
    return {"name": f"{PAIR}/table3_pretraining", "settings": {}, "together": 1, "share": SHARE,
            "runs": {"ResidualKD": {f"{PAIR}/table3_pretraining/ResidualKD_s10": cfg}}}


def stage(seeds, per_batch=False, **common):
    runs = {label: {f"{PAIR}/table3/{label}_s{seed}": {"kind": "original", "entry": entry, "options": options,
                                                       "seed": seed, **common} for seed in seeds}
            for label, (entry, options) in variants(per_batch).items()}
    return {"name": f"{PAIR}/table3{'_perbatch' if per_batch else ''}", "runs": runs, "settings": {}, "together": 1,
            "share": SHARE}


def command(cfg, out):
    """Command line of the original trainer. Paths are relative to the store."""
    entry = SETTINGS["runs"][cfg["entry"]]
    here = lambda path: os.path.relpath(ROOT / path, STORE)
    options = {
        **({} if cfg["entry"] == PRETRAINING else SETTINGS["common"]), **entry["options"],
        "base-path": ".", "model-path": f"models/{STUDENT}", "model-type": "gpt2",
        "teacher-model-path": f"models/{TEACHER}", "teacher-model-type": "qwen",
        "data-dir": cfg.get("data", "data/dolly") + "/", "save-dir": out.as_posix(), "seed": cfg["seed"],
        "eval-batch-size": cfg.get("eval_batch", 64), "batched-dev-eval": cfg["entry"] != PRETRAINING,
        "log-interval": cfg.get("log_interval", 10), "deepspeed": True,
        "deepspeed_config": here("baselines/configs/deepspeed/ds_config_bf16.json"), **cfg["options"],
    }
    if "epochs" in cfg:
        options["num-epochs"] = cfg["epochs"]
    if entry.get("projectors"):
        options["projector-config-path"] = here("baselines/configs/projector_config.json")
    if cfg["entry"].startswith("ResidualKD") and cfg["entry"] != PRETRAINING:
        options["residualkd-projector-load-path"] = cfg.get("projector", PROJECTOR)
    line = [sys.executable, "-u", str(ROOT / entry["script"])]
    for key, value in options.items():
        if value is True:
            line.append(f"--{key}")
        elif value is not False:
            line += [f"--{key}", str(value)]
    return line


def environment():
    """One process that deepspeed takes for a distributed run."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # The folder of the script comes first, so the code in DSKDv2 only adds ppd and ppd_plugin to the baselines.
    paths = [ROOT / "baselines", ROOT / "DSKDv2/code", ROOT / "baselines/ALM/tokenkit-main", ROOT / "trainer"]
    return {**os.environ, "RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port), "PYTHONPATH": os.pathsep.join(map(str, paths)), "WANDB_DISABLED": "true",
            "TOKENIZERS_PARALLELISM": "false"}


def history(output):
    """Development scores of all epochs, from the names of the checkpoints in the output of the trainer."""
    found = {m.groups() for m in CHECKPOINT.finditer(output)}
    return sorted(({"epoch": int(e), "step": int(s), "dev_loss": float(l), "dev_dolly": float(r)} for e, s, l, r in found),
                  key=lambda row: row["epoch"])


def export_adapter(checkpoint, target):
    """The chosen adapter as safetensors, with the public name of its base model."""
    import torch
    from safetensors.torch import save_file

    target.mkdir(parents=True, exist_ok=True)
    for path in checkpoint.iterdir():
        if path.suffix in (".json", ".txt", ".pt"):
            shutil.copy(path, target / path.name)
    weights = torch.load(checkpoint / "adapter_model.bin", map_location="cpu", weights_only=True)
    save_file({k: v.contiguous() for k, v in weights.items()}, target / "adapter_model.safetensors", metadata={"format": "pt"})
    config = json.loads((target / "adapter_config.json").read_text())
    config["base_model_name_or_path"] = hub_name(STUDENT)
    (target / "adapter_config.json").write_text(json.dumps(config, indent=2))


def run(cfg, out, shared):
    """Train with the original script, then score its best checkpoint like every other run."""
    began = time.time()
    for name in ("steps.jsonl", "result.json"):  # the original trainers start from the beginning
        (out / name).unlink(missing_ok=True)
    for old in out.glob("epoch*_step*"):
        shutil.rmtree(old)
    line = command(cfg, out)
    (out / "command.json").write_text(json.dumps([os.path.relpath(x, STORE) if os.path.isabs(x) else x for x in line], indent=1))
    log = out / "train.log"
    start = log.stat().st_size if log.exists() else 0  # an earlier attempt may be in the same file
    subprocess.run(line, env=environment(), check=True)  # its output goes to the log of this run
    output = log.read_bytes()[start:].decode("utf-8", errors="ignore")
    result = {"config": cfg, "train_seconds": round(time.time() - began)}
    if cfg["entry"] == PRETRAINING:
        (out / "projector_best.pt").stat()  # fails when the script has ended without a projector
        losses = re.findall(r"Pretrain eval loss = ([\d.]+)", output)
        return {**result, "dev_loss": [float(x) for x in losses], "seconds": round(time.time() - began)}

    import torch
    from fast_eval import DEV_SETS, TEST_SETS, Evaluator, format_result
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "evaluator" not in shared:
        shared["evaluator"] = Evaluator("data")  # starts its workers before CUDA
    result["history"] = history(output)
    checkpoint = max(out.glob("epoch*_step*"), key=lambda path: float(CHECKPOINT.search(path.name)[4]))
    match = CHECKPOINT.search(checkpoint.name)
    result["best"] = {"epoch": int(match[1]), "score": float(match[4])}  # ROUGE-L on Dolly dev
    export_adapter(checkpoint, out / "best")
    shutil.rmtree(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(f"models/{STUDENT}", torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, out / "best").merge_and_unload().cuda().eval()
    tokenizer = AutoTokenizer.from_pretrained(f"models/{STUDENT}")
    evaluator, batch = shared["evaluator"], cfg.get("test_batch", 160)  # other runs use the same GPU
    if cfg.get("test", True):
        result["test"] = evaluator.run(model, tokenizer, TEST_SETS, (10, 20, 30, 40, 50), batch, dump=out / "responses")
        print("test", format_result(result["test"]), flush=True)
        result["dev"] = evaluator.run(model, tokenizer, DEV_SETS, (10,), batch)
        print("dev", format_result(result["dev"]), flush=True)
    result["seconds"] = round(time.time() - began)
    return result
