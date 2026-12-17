"""How closely trained students follow the teacher's state changes on held-out text.

PPD's distance over two spans is the sum of a relative-magnitude part (a squared Hellinger
distance between the shares of squared length) and a weighted directional part. This module
measures both parts on examples that no run has seen, next to the per-span distance and the
student's predictions. The quantities are averaged as in the training loss: over windows, then
over examples, then over layers with the Block Influence weights.
"""
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from fast_distill import (
    EPS, Config, Examples, calibrate_projections, forward_padded, read_rows, select_pairs, token_map,
)
from impact_utils import compute_vocab_projection

PARTS = ("paired", "magnitude", "direction", "separate", "drift")


def window_terms(ds, dt):
    """Values per window of two consecutive spans, for increments [..., spans, width].

    paired = magnitude + direction. `separate` gives each span its own cosine. `drift` is the
    change of log(|s| / |t|) from the first span to the second.
    """
    ns, nt, dot = ds.square().sum(-1), dt.square().sum(-1), (ds * dt).sum(-1)
    ns, nt = ns.clamp_min(EPS ** 2), nt.clamp_min(EPS ** 2)
    span = 1 - dot / (ns * nt).sqrt()

    def pool(x):
        return x[..., :-1] + x[..., 1:]

    scale = (pool(ns) * pool(nt)).sqrt()
    paired = 1 - pool(dot) / scale
    magnitude = 1 - pool((ns * nt).sqrt()) / scale
    ratio = 0.5 * (ns.log() - nt.log())
    return {"paired": paired, "magnitude": magnitude, "direction": paired - magnitude,
            "separate": pool(span) / 2, "drift": ratio.diff(dim=-1).abs()}


def load(path, device, dtype):
    return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()


@torch.no_grad()
def report(students, initial, teacher, data, layers=6, tau=2.0, ridge=1.0, calibration=1024, limit=0,
           batch=16, bi_cache=None, device="cuda", dtype=torch.bfloat16, pairs=None, per_example=False, **types):
    """`students` maps labels to checkpoints. `initial` is the student before training.

    Both maps are the ones used in training: they depend on the initial student only. With `per_example`, every
    student also gets the cosine of each held-out row with a shared boundary, per selected layer, and the numbers
    of those rows.
    """
    device = torch.device(device)
    s_tok, t_tok = AutoTokenizer.from_pretrained(initial), AutoTokenizer.from_pretrained(teacher)
    if "qwen" in type(t_tok).__name__.lower():
        t_tok.eos_token_id = 151643  # as Distiller.load_tokenizer does
    big, small = load(teacher, device, dtype), load(initial, device, dtype)
    if pairs is None:
        cfg = Config(student=str(initial), teacher=str(teacher), data=str(data), layers=layers, tau=tau, **types)
        pairs = select_pairs(cfg, SimpleNamespace(teacher_model=big, student_model=small, teacher_tokenizer=t_tok),
                             device, bi_cache)

    def examples(name, count):
        rows = read_rows(Path(data) / name, count)
        answers = [r["output"][0] if isinstance(r["output"], list) else r["output"] for r in rows]
        return Examples([r["prompt"] for r in rows], answers, s_tok, t_tok)

    maps = {
        "vocab": [compute_vocab_projection(big, small, t_tok, s_tok, lambda_reg=ridge).to(device).float()] * len(pairs),
        "procrustes": calibrate_projections("procrustes", small, big, examples("train.jsonl", calibration), pairs,
                                            device, calibration),
    }
    del small
    held_out = examples("dev.jsonl", limit)
    rows = held_out.rows
    table = token_map(s_tok, t_tok, big.get_output_embeddings().weight.size(0), "eos").to(device)
    chunks = [range(a, min(a + batch, len(rows))) for a in range(0, len(rows), batch)]

    targets, choices, kept = {k: {} for k in maps}, {}, {k: [] for k in maps}
    for part in chunks:
        states = forward_padded(big, [rows[i]["t"] for i in part], device, True).hidden_states
        for b, i in enumerate(part):
            r = rows[i]
            at = torch.from_numpy(r["align_t"]).to(device)
            choices[i] = table[big.get_output_embeddings()(states[-1][b, at]).argmax(-1)]
            if len(r["bound_t"]) < 2:
                continue
            at = torch.from_numpy(r["bound_t"]).to(device)
            raw = [states[l][b, at].float().diff(dim=0) for l, _, _ in pairs]
            for kind, projections in maps.items():
                seen = torch.stack([x @ w for x, w in zip(raw, projections)])
                targets[kind][i] = seen
                kept[kind].append(torch.stack([s.square().sum() / x.square().sum().clamp_min(EPS ** 2)
                                               for s, x in zip(seen, raw)]))
    del big, states
    if device.type == "cuda":
        torch.cuda.empty_cache()

    weights = torch.tensor([w for _, _, w in pairs], device=device)
    result = {
        "layers": [(int(l), int(m), float(w)) for l, m, w in pairs], "examples": len(rows),
        "with_window": sum(len(r["bound_s"]) > 2 for r in rows),
        "energy": {k: torch.stack(v).mean(0).tolist() for k, v in kept.items()}, "students": {},
    }
    for label, path in {"initial": initial, **students}.items():
        model = load(path, device, dtype)
        sums = {kind: {p: [] for p in PARTS} for kind in maps}
        cosine, loss, entropy, hits, tokens, agree, aligned = {k: [] for k in maps}, 0., 0., 0, 0, 0, 0
        used = []
        for part in chunks:
            out = forward_padded(model, [rows[i]["s"] for i in part], device, True)
            for b, i in enumerate(part):
                r = rows[i]
                first, n = r["ps"] - 1, len(r["s"]) - 1
                logits = model.get_output_embeddings()(out.last_hidden_state[b, first:n]).float()
                answer = torch.from_numpy(r["s"][first + 1:]).to(device)
                loss += float(F.cross_entropy(logits, answer, reduction="sum"))
                entropy += float(torch.distributions.Categorical(logits=logits).entropy().sum())
                guess = logits.argmax(-1)
                hits += int(guess.eq(answer).sum())
                tokens += len(answer)
                agree += int(guess[torch.from_numpy(r["align_s"]).to(device)].eq(choices[i]).sum())
                aligned += len(choices[i])
                if i not in targets["vocab"]:
                    continue
                used.append(i)
                at = torch.from_numpy(r["bound_s"]).to(device)
                ds = torch.stack([out.hidden_states[m][b, at].float().diff(dim=0) for _, m, _ in pairs])
                for kind in maps:
                    dt = targets[kind][i]
                    cosine[kind].append(F.cosine_similarity(ds, dt, dim=-1, eps=EPS).mean(-1))
                    if ds.size(1) > 1:
                        for p, value in window_terms(ds, dt).items():
                            sums[kind][p].append(value.mean(-1))
        entry = {"nll": loss / tokens, "entropy": entropy / tokens, "top1": hits / tokens, "agree": agree / max(aligned, 1)}
        for kind in maps:
            entry[kind] = {"cosine_by_layer": torch.stack(cosine[kind]).mean(0).tolist()}
            if per_example:
                entry[kind]["cosine_by_example"] = [[round(v, 5) for v in row] for row in torch.stack(cosine[kind]).tolist()]
            for p in PARTS:
                values = torch.stack(sums[kind][p])  # [examples, layers]
                one = values @ weights
                entry[kind][p] = float(one.mean())
                entry[kind][p + "_se"] = float(one.std() / math.sqrt(len(one)))
                entry[kind][p + "_by_layer"] = values.mean(0).tolist()
        if per_example:
            entry["examples_used"] = used
        result["students"][label] = entry
        print(label, {k: round(entry["procrustes"][k], 4) for k in PARTS}, f"nll {entry['nll']:.4f}",
              f"entropy {entry['entropy']:.4f} agree {entry['agree']:.4f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result
