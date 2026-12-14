"""Two measures of stored test responses besides ROUGE-L: BERTScore and an open LLM judge.

`judge` shows a language model one instruction, the human answer and two responses. It reads the
probabilities of the answers A, B and C (equal) at the first position, once for each order of the two
responses, so a preference for a position cancels out.
"""
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from fast_eval import TEST_SETS, load_rows

SYSTEM = "You are an impartial judge of written answers."
QUESTION = """Two assistants answered the same instruction. Decide which response fulfills the instruction better. \
Consider correctness first, then relevance and completeness, then clarity. The reference answer was written by a \
person and serves as orientation. A good response may differ from it. Ignore the order of the responses, and do not \
prefer a response because it is longer.

[Instruction]
{instruction}

[Reference answer]
{reference}

[Response A]
{a}

[Response B]
{b}

Which response is better? Reply with one letter: A if response A is better, B if response B is better, C if both are \
equally good or equally bad."""


def responses(store, run, name, generation):
    """Stored responses of a training run or of a public checkpoint."""
    folder = Path(store) / "runs" / run / "responses"
    folder = folder if folder.exists() else Path(store) / "responses" / run
    return json.loads((folder / f"{name}_s{generation}.json").read_text(encoding="utf-8"))


def batches(lengths, tokens):
    """Indices in order of length, cut so that a padded batch holds at most `tokens`."""
    order, a = sorted(range(len(lengths)), key=lengths.__getitem__), 0
    while a < len(order):
        b = a + 1
        while b < len(order) and (b + 1 - a) * lengths[order[b]] <= tokens:
            b += 1
        yield order[a:b]
        a = b


# ---------------------------------------------------------------------------
# BERTScore
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed(texts, tok, model, tokens=40000):
    ids = [tok(t, truncation=True, max_length=512)["input_ids"] for t in texts]
    out = [None] * len(ids)
    for part in batches([len(x) for x in ids], tokens):
        n = max(len(ids[i]) for i in part)
        x = torch.full((len(part), n), tok.pad_token_id)
        for k, i in enumerate(part):
            x[k, :len(ids[i])] = torch.tensor(ids[i])
        states = model(x.cuda(), attention_mask=(x != tok.pad_token_id).cuda()).last_hidden_state.float()
        states = F.normalize(states, dim=-1)
        for k, i in enumerate(part):
            out[i] = states[k, 1:len(ids[i]) - 1].half()  # without the two special tokens
    return out


def match(c, r):
    """F1 of greedy matching between two sets of unit vectors."""
    if not len(c) or not len(r):
        return 0.
    s = c.float() @ r.float().T
    p, q = s.max(1).values.mean(), s.max(0).values.mean()
    return float(2 * p * q / (p + q))


def bertscore(store, runs, generations=(10,), name="FacebookAI/roberta-large", revision="main", layer=17):
    """F1 of BERTScore with the default model and layer of its reference implementation, best over references."""
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModel.from_pretrained(name, revision=revision, num_hidden_layers=layer, torch_dtype=torch.float16).cuda().eval()
    result = {run: {} for run in runs}
    for data, path in TEST_SETS.items():
        answers = load_rows(Path(store) / "data" / path)[1]
        flat = [(i, x.strip()) for i, group in enumerate(answers) for x in group]
        references, scores, t = embed([x for _, x in flat], tok, model), {}, time.time()
        for run in runs:
            for g in generations:
                texts = [x.strip() for x in responses(store, run, data, g)]
                unique = list(dict.fromkeys(texts))
                known, best = dict(zip(unique, embed(unique, tok, model))), [0.] * len(answers)
                for (i, _), r in zip(flat, references):
                    best[i] = max(best[i], match(known[texts[i]], r))
                scores.setdefault(run, []).append(best)
            result[run][data] = [[round(100 * x, 3) for x in row] for row in scores[run]]
            print(data, run, f"{100 * sum(map(sum, scores[run])) / sum(map(len, scores[run])):.2f} {time.time() - t:.0f}s", flush=True)
    return result


# ---------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------

def instruction(prompt):
    """The instruction and its input, without the template around them."""
    return prompt.split("### Instruction:", 1)[-1].split("### Response:", 1)[0].strip()


@torch.no_grad()
def judge(store, repo, revision, comparisons, sets=("dolly", "selfinst", "vicuna"), generation=10, tokens=40000, limit=0):
    """`comparisons` maps a label to two runs. Returns, per prompt, P(first is better) and P(second is better)."""
    start = time.time()
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision, torch_dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, attn_implementation="sdpa").eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    letters = torch.tensor([tok.encode(x, add_special_tokens=False)[-1] for x in "ABC"]).cuda()
    print(f"{repo} ready in {time.time() - start:.0f}s", flush=True)
    jobs, texts, result = [], [], {}
    for label, (first, second) in comparisons.items():
        result[label] = {"runs": [first, second], "sets": {}}
        for name in sets:
            prompts, answers = load_rows(Path(store) / "data" / TEST_SETS[name])
            one, two = (responses(store, run, name, generation) for run in (first, second))
            count = limit or len(prompts)
            result[label]["sets"][name] = [[None, None] for _ in prompts[:count]]
            for i, (p, a, x, y) in enumerate(zip(prompts[:count], answers, one, two)):
                x, y = x.strip(), y.strip()
                if x == y:
                    result[label]["sets"][name][i] = [[0., 0., 1.]] * 2
                    continue
                for order, (u, v) in enumerate(((x, y), (y, x))):
                    text = QUESTION.format(instruction=instruction(p), reference=a[0].strip(),
                                           a=u or "(empty)", b=v or "(empty)")
                    texts.append(tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                          {"role": "user", "content": text}],
                                                         tokenize=False, add_generation_prompt=True))
                    jobs.append((label, name, i, order))
    ids = tok(texts, add_special_tokens=False)["input_ids"]
    lengths = [len(x) for x in ids]
    print(f"{len(jobs)} judgments, {sum(lengths) / 1e6:.1f}M tokens, longest {max(lengths)}", flush=True)
    mass, done = 0., 0
    for k, part in enumerate(reversed(list(batches(lengths, tokens)))):
        n = max(lengths[i] for i in part)
        x = torch.full((len(part), n), pad)
        mask = torch.zeros_like(x)
        for row, i in enumerate(part):
            x[row, n - lengths[i]:], mask[row, n - lengths[i]:] = torch.tensor(ids[i]), 1
        out = model(input_ids=x.cuda(), attention_mask=mask.cuda(), use_cache=False, logits_to_keep=1)
        p = out.logits[:, -1].float().softmax(-1)[:, letters]
        mass += float(p.sum())
        p = (p / p.sum(-1, keepdim=True)).cpu().tolist()
        for i, (a, b, c) in zip(part, p):
            label, name, prompt, order = jobs[i]
            result[label]["sets"][name][prompt][order] = [round(v, 4) for v in ((a, b, c) if order == 0 else (b, a, c))]
        done += len(part)
        if k % 50 == 0:
            print(f"{done}/{len(jobs)} {time.time() - start:.0f}s mass on A, B, C {mass / done:.3f}", flush=True)
    return {"judge": repo, "revision": revision, "generation": generation, "mass": mass / max(done, 1), "comparisons": result}
