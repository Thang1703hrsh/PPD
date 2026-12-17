"""Scores and analyses of stored models. Every function returns what goes into the `result.json` of its run."""
import json
import os
from pathlib import Path

from runner.models import JUDGE, MODELS, ROBERTA
from runner.suites import PAIRS


def evaluate(cfg, out, shared):
    """ROUGE-L of any checkpoint on the test and the development sets."""
    import torch
    from fast_eval import DEV_SETS, TEST_SETS, Evaluator, format_result
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if "evaluator" not in shared:
        shared["evaluator"] = Evaluator("data")
    evaluator, batch = shared["evaluator"], cfg.get("batch", 2000)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16).cuda().eval()
    eos = 151643 if model.config.model_type.startswith("qwen") else None  # as Distiller.load_tokenizer does
    result = {"config": cfg}
    result["test"] = evaluator.run(model, tokenizer, TEST_SETS, cfg["seeds"], batch, eos=eos, dump=out / "responses")
    print("test", format_result(result["test"]), flush=True)
    result["dev"] = evaluator.run(model, tokenizer, DEV_SETS, cfg["seeds"][:1], batch, eos=eos)
    print("dev", format_result(result["dev"]), flush=True)
    return result


def on_states(report, cfg, **options):
    """`students` maps labels to runs. Runs without a checkpoint are left out. Without `students` in `cfg`, only
    the student before training is measured."""
    pair = PAIRS[cfg["pair"]]
    students = {label: f"runs/{run}/best" for label, run in cfg.get("students", {}).items()
                if Path(f"runs/{run}/best/config.json").exists()}
    if cfg.get("students") and not students:
        raise FileNotFoundError(f"no trained student of {cfg['pair']} is stored")
    types = {k: pair[k] for k in ("student_type", "teacher_type") if k in pair}
    result = report(students, f"models/{pair['student']}", f"models/{pair['teacher']}", "data/dolly",
                    layers=pair["layers"], limit=cfg.get("limit", 0), bi_cache=Path("bi") / f"{pair['teacher']}.json",
                    **types, **options)
    return {"config": cfg, **result}


def align(cfg, out, shared):
    """PPD's distance on examples that no run has seen, see trainer/alignment_report.py."""
    from alignment_report import report
    return on_states(report, cfg)


def cloud(cfg, out, shared):
    """The cosine of every held-out response under both maps, for the student before training."""
    from alignment_report import report
    return on_states(report, cfg, per_example=True)


def structure(cfg, out, shared):
    """Similarity of teacher and student without a map, see trainer/structure_report.py."""
    from structure_report import structure as report
    return on_states(report, cfg)


def stored(runs):
    return [run for run in runs if Path(f"runs/{run}/responses/vicuna_s10.json").exists()]


def bertscore(cfg, out, shared):
    """BERTScore of stored responses, see trainer/response_metrics.py."""
    from response_metrics import bertscore as score

    result = score(".", stored(cfg["runs"]), name=ROBERTA[0], revision=ROBERTA[1])
    means = {run: {k: sum(map(sum, v)) / sum(map(len, v)) for k, v in sets.items()} for run, sets in result.items()}
    (out / "per_example.json").write_text(json.dumps(result))
    return {"config": cfg, "mean": means}


def judge(cfg, out, shared):
    """Pairwise preferences of an open model between stored responses, see trainer/response_metrics.py."""
    from response_metrics import judge as compare

    comparisons = {label: runs for label, runs in cfg["comparisons"].items() if len(stored(runs)) == 2}
    result = compare(".", *JUDGE, comparisons, limit=cfg.get("limit", 0))
    (out / "per_example.json").write_text(json.dumps(result))
    summary = {}
    for label, entry in result["comparisons"].items():
        summary[label] = {"runs": entry["runs"]}
        for name, rows in entry["sets"].items():
            wins = [sum(order[0] for order in row) / 2 for row in rows]
            losses = [sum(order[1] for order in row) / 2 for row in rows]
            summary[label][name] = {"first_better": sum(wins) / len(wins), "second_better": sum(losses) / len(losses)}
    return {"config": cfg, "judge": JUDGE[0], "mass": result["mass"], "mean": summary}
