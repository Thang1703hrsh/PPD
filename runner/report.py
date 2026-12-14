"""Tables of everything that is stored: one row per run in runs.csv, and means over training seeds in tables.md."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from runner.hub import TITLES, finished_runs
from runner.models import MODELS, STORE
from runner.original import BASELINES

SETS = ("dolly", "sinst", "selfinst", "dialogsum", "vicuna")
NAMES = {"dolly": "Dolly", "sinst": "S-NI", "selfinst": "SelfInst", "dialogsum": "DialogSum", "vicuna": "Vicuna",
         "base": "DSKDv2", "ppd": "PPD", "impact": "IMPACT", "sft": "SFT"}


def repetition(folder):
    """Share of word trigrams that repeat an earlier one of the same response, on Dolly with generation seed 10."""
    path = folder / "responses/dolly_s10.json"
    if not path.exists():
        return None
    repeated = total = 0
    for text in json.loads(path.read_text(encoding="utf-8")):
        words = text.lower().split()
        trigrams = list(zip(words, words[1:], words[2:]))
        repeated += len(trigrams) - len(set(trigrams))
        total += len(trigrams)
    return 100 * repeated / max(total, 1)


def rows():
    """One row per finished run that has scores."""
    for name in finished_runs():
        result = json.loads((STORE / "runs" / name / "result.json").read_text(encoding="utf-8"))
        if "test" not in result and "dev" not in result:
            continue
        pair, stage, last = (name.split("/") + [""])[:3]
        label, seed = re.fullmatch(r"(.*?)(?:_s(\d+))?", last).groups()
        row = {"run": name, "pair": pair, "stage": stage, "setting": label, "seed": seed or "",
               "dev": result.get("dev", {}).get("avg"), **{k: result.get("test", {}).get(k, {}).get("mean") for k in SETS},
               "test": result.get("test", {}).get("avg"), "repeated_trigrams": repetition(STORE / "runs" / name),
               "words": result.get("test", {}).get("dolly", {}).get("words"),
               "epoch": result.get("best", {}).get("epoch"), "train_seconds": result.get("train_seconds"),
               "seconds": result.get("seconds"), "peak_gb": result.get("peak_gb")}
        config = result.get("config", {})
        for key in ("lr", "epochs", "batch", "weight", "layers", "objective", "kd_rate", "unknown", "lora", "projection"):
            row[key] = config.get(key) if config.get("method") or key in config else None
        yield row


def spread(values):
    return f"{mean(values):.2f}" + (f" ± {stdev(values):.2f}" if len(values) > 1 else "")


def table(groups, head="Setting"):
    """Markdown. `groups` maps a label to its rows."""
    lines = [f"| {head} | seeds | " + " | ".join(NAMES[k] for k in SETS) + " | Average | Dev | Repeated trigrams (%) |",
             "|---|---:|" + "---:|" * (len(SETS) + 3)]
    for label, own in groups.items():
        cells = [f"{mean(r[k] for r in own):.2f}" if all(r[k] is not None for r in own) else "" for k in SETS]
        for key in ("test", "dev", "repeated_trigrams"):
            values = [r[key] for r in own if r[key] is not None]
            cells.append(spread(values) if values else "")
        lines.append(f"| {label} | {len(own)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def grouped(rows, pair, stage):
    groups = defaultdict(list)
    for row in rows:
        if row["pair"] == pair and row["stage"] == stage:
            groups[row["setting"]].append(row)
    return groups


def order_table3(groups):
    labels = [f"{b}{x}" for b in BASELINES for x in ("", "_matched", "_IMPACT", "_PPD", "_IMPACT_perbatch", "_PPD_perbatch")]
    return {label: groups[label] for label in labels if label in groups}


def differences(groups, own="ppd"):
    """PPD minus every other method, over the training seeds that both have."""
    lines = []
    mine = {r["seed"]: r["test"] for r in groups.get(own, []) if r["test"] is not None}
    for label in ("base", "impact", "sft"):
        other = {r["seed"]: r["test"] for r in groups.get(label, []) if r["test"] is not None}
        both = sorted(set(mine) & set(other))
        if both:
            gaps = [mine[s] - other[s] for s in both]
            lines.append(f"- PPD minus {NAMES[label]}: {spread(gaps)} ({', '.join(f'{g:+.2f}' for g in gaps)})")
    return "\n".join(lines)


def paper(pair):
    """Scores that the IMPACT paper reports for this pair in its Tables 1 to 3."""
    known = json.loads((Path(__file__).parent / "impact_paper.json").read_text(encoding="utf-8")).get(pair)
    if not known:
        return []
    lines = ["| Method | " + " | ".join(NAMES[k] for k in SETS) + " | Average |", "|---|" + "---:|" * (len(SETS) + 1)]
    lines += [f"| {label} | " + " | ".join(f"{v:.2f}" for v in (*values, mean(values))) + " |" for label, values in known.items()]
    return [("Reported in the IMPACT paper", "\n".join(lines))]


def sections(rows):
    """pair: list of (title, markdown)."""
    result, stages = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["stage"] not in stages[row["pair"]]:
            stages[row["pair"]].append(row["stage"])
    for pair, names in stages.items():
        for stage in sorted(names, key=lambda s: (s != "final", s.startswith("tune"), s)):
            groups = grouped(rows, pair, stage)
            if stage == "table3":
                groups = order_table3(groups)
            text = table({NAMES.get(k, k): v for k, v in groups.items()}, "Model" if pair == "analysis" else "Setting")
            extra = differences(groups)
            result[pair].append((stage, text + (f"\n\n{extra}" if extra else "")))
        result[pair] += paper(pair)
    return result


def write():
    """Write store/tables and return the folder."""
    folder, every = STORE / "tables", list(rows())
    folder.mkdir(parents=True, exist_ok=True)
    if every:
        with (folder / "runs.csv").open("w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, fieldnames=list(every[0]), lineterminator="\n")
            out.writeheader()
            out.writerows({k: f"{v:.4f}" if isinstance(v, float) and k not in ("lr", "weight", "kd_rate") else v
                           for k, v in row.items()} for row in every)
    text = ["# Results", "ROUGE-L, mean over five generation seeds, then mean ± standard deviation over training seeds."]
    for pair, parts in sections(every).items():
        text.append(f"## {TITLES.get(pair, pair)}")
        text += [f"### {stage}\n\n{body}" for stage, body in parts]
    (folder / "tables.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
    return folder


def cards():
    """README of every repository on the Hub."""
    result = {}
    for pair, parts in sections(list(rows())).items():
        base = {"gpt2_340m": "gpt2_medium", "gpt2_1.5b": "gpt2_xl", "tinyllama_1.1b": "tinyllama", "opt_2.7b": "opt"}.get(pair)
        meta = ["---", "library_name: transformers", *([f"base_model: {MODELS[base][0]}"] if base else []),
                "tags:", "- knowledge-distillation", "- cross-tokenizer", "---"]
        use = ("Each folder is one training run: `best/` has the model and its tokenizer, `steps.jsonl` every loss term of "
               "every step, `history.json` the means of each epoch, `result.json` the settings and scores, `responses/` the "
               "generated texts and `train.log` the output of the process.\n\n```python\nfrom transformers import "
               "AutoModelForCausalLM, AutoTokenizer\nmodel = AutoModelForCausalLM.from_pretrained(\"<this repository>\", "
               "subfolder=\"final/ppd_s10/best\")\n```")
        body = "\n\n".join(f"## {stage}\n\n{text}" for stage, text in parts)
        result[pair] = "\n".join(meta) + f"\n\n# Paired Prefix Distillation: {TITLES.get(pair, pair)}\n\n{use}\n\n{body}\n"
    return result
