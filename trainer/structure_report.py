"""Does a student arrange the text as its teacher does? Two measures without any map between their spaces.

* Structure distance of DSKD (Zhang et al., 2024): within one response, the matrix of cosines between
  all pairs of states, and the matrix of inner products normalized by row. The distance is the mean
  absolute difference between the matrices of the two models. Different tokenizers give matrices of
  different sizes, so the states are taken at the shared boundaries.
* Linear CKA (Kornblith et al., 2019) between the increments of two aligned layers over all responses.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from alignment_report import load
from fast_distill import Config, Examples, forward_padded, read_rows, select_pairs


def matrices(h):
    """Cosine structure, row-normalized inner products and the cosines between increments."""
    unit, inner = F.normalize(h, dim=-1), h @ h.T
    d = F.normalize(h.diff(dim=0), dim=-1)
    return unit @ unit.T, inner / inner.sum(1, keepdim=True), d @ d.T


@torch.no_grad()
def structure(students, initial, teacher, data, layers=6, tau=2.0, limit=0, batch=16, bi_cache=None, device="cuda",
              dtype=torch.bfloat16, pairs=None, **types):
    device = torch.device(device)
    s_tok, t_tok = AutoTokenizer.from_pretrained(initial), AutoTokenizer.from_pretrained(teacher)
    if "qwen" in type(t_tok).__name__.lower():
        t_tok.eos_token_id = 151643  # as Distiller.load_tokenizer does
    big = load(teacher, device, dtype)
    if pairs is None:
        small = load(initial, device, dtype)
        cfg = Config(student=str(initial), teacher=str(teacher), data=str(data), layers=layers, tau=tau, **types)
        pairs = select_pairs(cfg, SimpleNamespace(teacher_model=big, student_model=small, teacher_tokenizer=t_tok),
                             device, bi_cache)
        del small
    raw = read_rows(Path(data) / "dev.jsonl", limit)
    answers = [r["output"][0] if isinstance(r["output"], list) else r["output"] for r in raw]
    rows = [r for r in Examples([r["prompt"] for r in raw], answers, s_tok, t_tok).rows if len(r["bound_s"]) > 2]
    chunks = [rows[a:a + batch] for a in range(0, len(rows), batch)]
    place = [[(torch.from_numpy(r["bound_s"]).to(device), torch.from_numpy(r["bound_t"]).to(device)) for r in part]
             for part in chunks]

    last, increments = [], []
    for part, at in zip(chunks, place):
        states = forward_padded(big, [r["t"] for r in part], device, True).hidden_states
        for b, (_, t) in enumerate(at):
            last.append(matrices(states[-1][b, t].float()))
            increments.append([states[l][b, t].float().diff(dim=0).to(dtype) for l, _, _ in pairs])
    del big, states
    if device.type == "cuda":
        torch.cuda.empty_cache()

    result = {"layers": [(int(l), int(m), float(w)) for l, m, w in pairs], "examples": len(rows), "students": {}}
    for label, path in {"initial": initial, **students}.items():
        model, distance, k = load(path, device, dtype), [], 0
        sums = [None] * len(pairs)
        for part, at in zip(chunks, place):
            states = forward_padded(model, [r["s"] for r in part], device, True).hidden_states
            for b, (s, _) in enumerate(at):
                own = matrices(states[-1][b, s].float())
                distance.append(torch.stack([(x - y).abs().mean() * (len(x) if i == 1 else 1)
                                             for i, (x, y) in enumerate(zip(own, last[k]))]))
                for j, (_, m, _) in enumerate(pairs):
                    x, y = states[m][b, s].float().diff(dim=0).double(), increments[k][j].double()
                    new = [len(x), x.sum(0), y.sum(0), x.T @ x, y.T @ y, x.T @ y]
                    sums[j] = new if sums[j] is None else [u + v for u, v in zip(sums[j], new)]
                k += 1
        cka = []
        for n, mx, my, xx, yy, xy in sums:  # centered over all increments
            xx, yy, xy = xx - torch.outer(mx, mx) / n, yy - torch.outer(my, my) / n, xy - torch.outer(mx, my) / n
            cka.append(float(xy.square().sum() / (xx.norm() * yy.norm())))
        d = torch.stack(distance).cpu()
        result["students"][label] = {
            "cka": cka, "cka_weighted": sum(c * w for c, (_, _, w) in zip(cka, pairs)),
            **{f"{name}_{kind}": float(v) for i, name in enumerate(("cosine", "inner", "increments"))
               for kind, v in (("mean", d[:, i].mean()), ("median", d[:, i].median()))},
            "per_example": [[round(float(v), 5) for v in row] for row in d],
        }
        print(label, {a: round(v, 4) for a, v in result["students"][label].items() if isinstance(v, float)},
              [round(c, 3) for c in cka], flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(structure(**json.loads(sys.argv[1])))[:2000])
