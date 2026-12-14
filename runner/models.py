"""Models and data of the experiments. Every model is pinned to one revision of its repository."""
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "trainer"))  # at the end, so it hides no module of the baselines
import cuda_home  # noqa: E402,F401  before anything that imports deepspeed

STORE = Path(os.environ.get("STORE") or ROOT / "store").resolve()  # models, data, runs and results
if not {"HF_HOME", "HF_HUB_CACHE"} & set(os.environ):
    os.environ["HF_HUB_CACHE"] = str(STORE / "cache")  # the models of the analyses, 48 GB that a home folder may not have

# name: (Hugging Face repository with an optional folder, revision). A LoRA adapter is followed by the same
# two fields of its base model, and the two are stored as one merged model.
QWEN_7B = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
MISTRAL_7B = ("mistralai/Mistral-7B-v0.1", "27d67f1b5f57dc0953326b2601d68371d40ea8da")
GPT2_XL = ("openai-community/gpt2-xl", "15ea56dee5df4983c59b2538573817e1667135e2")
TINYLLAMA = ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", "59f6f375b26bde864a6ca194a9a3044570490064")
MODELS = {
    "teacher_mcw": ("HoangTran223/MCW_KD_Teacher_Qwen1.5-1.8B", "a140e7c168e2f852f0b509050910426696a80c47"),
    "teacher_7b": ("HoangTran223/MCW_KD_Teacher_Qwen2.5-7B-Instruct", "061c575c4e78942116d5893bf9ac0cfb4a527ee9", *QWEN_7B),
    "teacher_mistral": ("HoangTran223/MCW_KD_Teacher_Mistral7B", "f0200866fd09645938becc771dbdc169b8f022e2", *MISTRAL_7B),
    "gpt2_medium": ("openai-community/gpt2-medium", "6dcaa7a952f72f9298047fd5137cd6e4f05f41da"),
    "gpt2_xl": GPT2_XL,
    "tinyllama": TINYLLAMA,
    "opt": ("facebook/opt-2.7b", "905a4b602cda5c501f1b3a2650a4152680238254"),
    # Students that other work has published. They are scored, not trained.
    "tinyllama_sft": ("HoangTran223/MCW_KD_TinyLLama_SFT", "bdd495bfb64f420d7ed534bcd0abbfa06b788c15", *TINYLLAMA),
    "tinyllama_uld": ("HoangTran223/MCW_KD_TinyLLama_ULD", "224f12f00bd2c9451506fbc4e6810ce783aefb2d", *TINYLLAMA),
    "tinyllama_mined": ("HoangTran223/MCW_KD_TinyLLama_MinED", "bd26be8b4ca023b184fbae20545d2a0878f7f795", *TINYLLAMA),
    "tinyllama_dskd": ("HoangTran223/MCW_KD_TinyLLama_DSKD", "6da8bc2b80c8894654e55197d2da5a2282630a9e", *TINYLLAMA),
    "tinyllama_mcw_hidden": ("HoangTran223/MCW_KD_TinyLLama_Hidden", "7ca743935a517d195836e061f926726bc6b61ce9", *TINYLLAMA),
    "tinyllama_mcw_logit": ("HoangTran223/MCW_KD_TinyLLama_Logit", "f262e9e7c3aef3719c82e129fd26fb1bfe9c9f5b", *TINYLLAMA),
    "opt_sft_minillm": ("MiniLLM/SFT-OPT-2.7B", "a1fc37e207138274eea31be13edf9804a5832a84"),
}
PUBLISHED = [name for name in MODELS if "_" in name and name.split("_")[0] in ("tinyllama", "opt")]
JUDGE = ("mistralai/Mistral-Small-24B-Instruct-2501", "8f4e4ef338fcc155464a42e15580e27a3bc91dd9")
ROBERTA = ("FacebookAI/roberta-large", "722cf37b1afa9454edce342e7895e588b6ff1d59")


def hub_name(name):
    """Repository of a model, for the configuration files that leave this machine."""
    return MODELS[name][0] if name in MODELS else name


def fetch(repo, revision, target):
    """Configuration, tokenizer and one copy of the weights. No code files."""
    from huggingface_hub import hf_hub_download, list_repo_files

    owner, title, *folder = repo.split("/", 2)
    repo, folder = f"{owner}/{title}", Path(*folder)
    files = [f for f in list_repo_files(repo, revision=revision) if Path(f).parent == folder]
    safe = [f for f in files if f.endswith(".safetensors") and "consolidated" not in f]
    weights = safe or [f for f in files if re.match(r"(adapter|pytorch)_model.*\.bin$", Path(f).name)]
    for f in [f for f in files if f.endswith((".json", ".txt"))] + weights:
        hf_hub_download(repo, f, revision=revision, local_dir=target / repo)
    return target / repo / folder, bool(safe)


def download(name):
    """Store one model as safetensors. Returns at once when it is already there."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target, cache = STORE / "models" / name, STORE / "download"
    if (target / "ready").exists():
        return
    print(f"{name}: {MODELS[name][0]}", flush=True)
    repo, revision, *base = MODELS[name]
    local, safe = fetch(repo, revision, cache)
    shutil.rmtree(target, ignore_errors=True)  # an earlier attempt that did not finish
    source = fetch(*base, cache)[0] if base else local
    if base or not safe:
        # A merged teacher is BF16, as in Distiller.load_teacher_model. Other weights keep their type.
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.bfloat16 if base else "auto")
        if base:
            model = PeftModel.from_pretrained(model, local).merge_and_unload()
        model.save_pretrained(target)
    else:
        shutil.copytree(local, target, ignore=shutil.ignore_patterns(".cache", "*.bin"))
    AutoTokenizer.from_pretrained(local if (local / "tokenizer_config.json").exists() else source).save_pretrained(target)
    (target / "ready").touch()
    if not base:
        shutil.rmtree(cache / repo, ignore_errors=True)  # base models stay for the next adapter


def prepare(names):
    """Download the models and copy the data. Files that exist are kept."""
    shutil.copytree(ROOT / "data", STORE / "data", dirs_exist_ok=True)
    for name in names:
        download(name)
    shutil.rmtree(STORE / "download", ignore_errors=True)
    missing = [name for name in names if not (STORE / "models" / name / "ready").exists()]
    if missing:
        raise SystemExit(f"not downloaded: {', '.join(missing)}")
