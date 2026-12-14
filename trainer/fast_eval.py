"""Batched sampling and ROUGE-L with the semantics of DSKDv2/code/evaluate_main.py.

Same prompts (first 256 tokens, left padded), same sampling (temperature 1, top-p 1,
no repeated 6-gram over prompt + response, 256 new tokens), same metric. Differences
are limited to speed. A prompt is read once for all its seeds, prompts of all sets are
grouped by length, finished rows leave the KV cache, the n-gram ban runs on the GPU and
ROUGE runs in worker processes.
"""
import json
import math
import re
import statistics
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F

from families import BufferedCache, core, fuse_gelu

MAX_LENGTH = 512
MAX_PROMPT = 256
TEST_SETS = {
    "dolly": "dolly/valid.jsonl",
    "sinst": "sinst/11_/valid.jsonl",
    "selfinst": "self-inst/valid.jsonl",
    "dialogsum": "dialogsum/valid.jsonl",
    "vicuna": "vicuna/valid.jsonl",
}
DEV_SETS = {  # (path, limit, no-repeat n-gram). Dolly dev uses the trainer's original decoding.
    "dolly": ("dolly/dev.jsonl", None, 0),
    "uinst": ("ood_dev/uinst2k.jsonl", None, 6),
    "sni_train": ("ood_dev/sni_train.jsonl", None, 6),
    "dialogsum": ("ood_dev/dialogsum.jsonl", None, 6),
}
SEEDS = (10, 20, 30, 40, 50)


def load_rows(path, limit=None):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rows = rows if limit is None else rows[:limit]
    prompts = [r["prompt"].replace("<n>", "\n") for r in rows]
    answers = [r["output"] if isinstance(r["output"], list) else [r["output"]] for r in rows]
    return prompts, answers


def ban_repeated_ngrams(scores, history, n, rows=None):
    """Vectorized NoRepeatNGramLogitsProcessor. `history` holds prompt + generated ids.

    `rows` is a mask of the rows it applies to.
    """
    if history.size(1) < n:
        return scores
    windows = history.unfold(1, n, 1)
    match = (windows[..., :-1] == history[:, None, -(n - 1):]).all(-1)
    if rows is not None:
        match = match & rows[:, None]
    penalty = torch.zeros_like(match, dtype=scores.dtype).masked_fill_(match, float("-inf"))
    return scores.scatter_add_(1, windows[..., -1], penalty)


class GPT2Decoder:
    """GPT-2 with a preallocated KV cache, which transformers 4.51 would copy at every step.

    The first call reads the prompts, and each of them becomes `copies` rows.
    """

    def __init__(self, model, buffer, copies):
        fuse_gelu(model)
        self.net, self.config, self.buffer, self.copies = core(model).transformer, model.config, buffer, copies
        self.cache = None

    @staticmethod
    def row_size(model, length):
        """Numbers that one row of the cache holds."""
        return model.config.n_layer * 2 * model.config.n_embd * length

    def __call__(self, tokens, mask, position, length):
        size, count = tokens.shape
        end = mask.size(1)
        start, heads, copies = end - count, self.config.n_head, 1
        if self.cache is None:
            copies, c = self.copies, self.config
            shape = c.n_layer, 2, size * copies, heads, length, c.n_embd // heads
            self.cache = self.buffer[:math.prod(shape)].view(shape)
        x = self.net.wte(tokens) + self.net.wpe(position)
        keep = mask[:, None, None].bool()
        if count > 1:
            causal = torch.ones(count, end, dtype=torch.bool, device=x.device).tril(start)
            # A padding row attends to itself, which keeps its unused state finite.
            own = torch.eye(count, end, dtype=torch.bool, device=x.device)
            keep = keep & causal | own
        for block, cache in zip(self.net.h, self.cache):
            q, k, v = (t.view(size, count, heads, -1).transpose(1, 2)
                       for t in block.attn.c_attn(block.ln_1(x)).chunk(3, -1))
            for part, value in zip(cache, (k, v)):
                part[:, :, start:end] = value if copies == 1 else value.repeat_interleave(copies, 0)
            if start:
                k, v = cache[0, :, :, :end], cache[1, :, :, :end]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
            x = x + block.attn.c_proj(y.transpose(1, 2).reshape(size, count, -1))
            x = x + block.mlp(block.ln_2(x))
        return self.net.ln_f(x[:, -1])

    def select(self, keep):
        for cache in self.cache:  # one layer at a time, inside the same buffer
            cache[:, :keep.numel()] = cache[:, keep]
        self.cache = self.cache[:, :, :keep.numel()]


class CachedDecoder:
    """Any causal model. Without a buffer it uses the cache of transformers, which the tests compare with."""

    def __init__(self, model, buffer, copies):
        self.model, self.base, self.cache = model, model.base_model, None
        self.buffer, self.copies = buffer, copies

    @staticmethod
    def row_size(model, length):
        return math.prod(BufferedCache.shape(model.config, 1, length))

    def __call__(self, tokens, mask, position, length):
        first = self.cache is None
        if first and self.buffer is not None:
            self.cache = BufferedCache(self.model.config, self.buffer, len(tokens), self.copies, length)
        out = self.base(input_ids=tokens, attention_mask=mask, position_ids=position,
                        past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        if first and self.copies > 1 and self.buffer is None:
            self.cache.batch_repeat_interleave(self.copies)
        return out.last_hidden_state[:, -1]

    def select(self, keep):
        (self.cache.batch_select_indices if self.buffer is None else self.cache.select)(keep)


def decoder_class(model):
    return GPT2Decoder if model.config.model_type == "gpt2" else CachedDecoder


@torch.inference_mode()
def sample_batch(model, input_ids, attention_mask, max_new_tokens, eos, ngram=0, greedy=False,
                 temperature=1.0, compact_every=8, generator=None, ban=None, copies=1, buffer=None, guard=None):
    """Sample one left-padded batch. Returns [B * copies, max_new_tokens], padded with EOS.

    The copies of a prompt are neighbours. `ban` holds one token per row that may not come first.
    `guard` is a mask of the rows that `ngram` applies to. `buffer` is memory for the keys and values.
    """
    device, head = input_ids.device, model.get_output_embeddings()
    decoder = (CachedDecoder if buffer is None else decoder_class(model))(model, buffer, copies)
    tokens, read = input_ids, attention_mask  # the first step reads each prompt once
    position = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)
    input_ids, attention_mask = (x.repeat_interleave(copies, 0) for x in (input_ids, attention_mask))
    size, width = input_ids.shape
    out = torch.full((size, max_new_tokens), eos, device=device, dtype=torch.long)
    rows = torch.arange(size, device=device)
    history = torch.full((size, width + max_new_tokens), eos, device=device, dtype=torch.long)
    history[:, :width] = input_ids
    mask = torch.ones_like(history)
    mask[:, :width] = attention_mask
    alive = torch.ones(size, device=device, dtype=torch.bool)
    guard = alive if guard is None else guard.repeat_interleave(copies)
    for step in range(max_new_tokens):
        length = width + step
        hidden = decoder(tokens, mask[:, :length] if step else read, position, width + max_new_tokens)
        if step == 0 and copies > 1:
            hidden, position = hidden.repeat_interleave(copies, 0), position.repeat_interleave(copies, 0)
        scores = head(hidden).float()
        if ban is not None and step == 0:
            scores.scatter_(1, ban[:, None], float("-inf"))
        if ngram:
            scores = ban_repeated_ngrams(scores, history[:, :length], ngram, guard)
        if greedy:
            token = scores.argmax(-1)
        else:
            token = torch.multinomial((scores / temperature).softmax(-1), 1, generator=generator).squeeze(1)
        token = torch.where(alive, token, eos)
        out[rows, step] = token
        history[:, length] = token
        alive = alive & (token != eos)
        position = position[:, -1:] + 1
        if (step + 1) % compact_every == 0:
            count = int(alive.sum())
            if count == 0:
                break
            if count < 0.8 * alive.numel():
                keep = alive.nonzero().squeeze(1)
                rows, history, mask, guard = rows[keep], history[keep], mask[keep], guard[keep]
                position, token, alive = position[keep], token[keep], alive[keep]
                decoder.select(keep)
        tokens = token[:, None]
    return out


def generate(model, tokenizer, prompts, seed, batch_size, ngram=6, greedy=False, eos=None,
             max_new_tokens=MAX_LENGTH - MAX_PROMPT, raw=False, temperature=1.0, ban=None, copies=1):
    """Return `copies` neighbouring responses per prompt, in the original order.

    `batch_size` is the largest number of rows. `ngram` can be a list with one value per prompt,
    which is 0 or a common number. `raw` keeps the decoded text as it is and also returns which
    responses ended by themselves. `ban` holds one token per prompt that the response may not
    start with.
    """
    eos = tokenizer.eos_token_id if eos is None else eos
    device, weight = next(model.parameters()).device, next(model.parameters())
    encoded = [ids[:MAX_PROMPT] for ids in tokenizer(prompts, add_special_tokens=False)["input_ids"]]
    order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i]))
    each = [ngram] * len(encoded) if isinstance(ngram, int) else ngram
    responses, finished = [None] * (copies * len(encoded)), [None] * (copies * len(encoded))
    was_training, start, buffer = model.training, 0, None
    model.eval()
    generator = torch.Generator(device).manual_seed(seed)  # leaves the dropout stream alone
    row_size = lambda i: decoder_class(model).row_size(model, len(encoded[i]) + max_new_tokens)
    if order:
        rows = min(batch_size, copies * len(order))
        if device.type == "cuda":
            torch.cuda.empty_cache()
            # A row also needs its logits and a share of the states while its prompt is read.
            extra = 16 * model.config.vocab_size + 30 * len(encoded[order[0]]) * model.config.hidden_size // copies
            rows = min(rows, int(.93 * torch.cuda.mem_get_info()[0]
                                 / (row_size(order[0]) * weight.element_size() + extra)))
        buffer = torch.empty(row_size(order[0]) * copies * math.ceil(max(rows, 1) / copies),
                             dtype=weight.dtype, device=device)
    while start < len(order):
        rows = batch_size
        if buffer is not None:  # shorter prompts leave room for more rows
            rows = min(rows, buffer.numel() // row_size(order[start]))
        chunk = order[start:start + max(1, rows // copies)]
        start += len(chunk)
        width = len(encoded[chunk[0]])
        ids = torch.full((len(chunk), width), eos, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(chunk):
            ids[row, width - len(encoded[i]):] = torch.tensor(encoded[i])
            mask[row, width - len(encoded[i]):] = 1
        column = lambda values: torch.tensor([values[i] for i in chunk], device=device)
        out = sample_batch(model, ids.to(device), mask.to(device), max_new_tokens, eos, ngram=max(each),
                           greedy=greedy, generator=generator, temperature=temperature, copies=copies, buffer=buffer,
                           ban=None if ban is None else column(ban), guard=column(each) > 0)
        ended = out[:, -1].eq(eos).tolist()
        places = [i * copies + c for i in chunk for c in range(copies)]
        for i, text, end in zip(places, tokenizer.batch_decode(out.cpu(), skip_special_tokens=True), ended):
            responses[i], finished[i] = text, end
    model.train(was_training)
    return (responses, finished) if raw else [text.replace("<n>", "\n").strip() for text in responses]


@lru_cache(None)
def _stemmer():
    from nltk.stem import porter
    return porter.PorterStemmer()


@lru_cache(None)
def _stem(word):
    return _stemmer().stem(word)


def _words(text):
    """The tokens of rouge_score with its stemmer."""
    return [_stem(w) if len(w) > 3 else w for w in re.sub("[^a-z0-9]+", " ", text.lower()).split()]


@lru_cache(None)
def _reference(text):
    """Number of tokens, and for each token a bit at every place where it occurs."""
    words, places = _words(text), {}
    for i, word in enumerate(words):
        places[word] = places.get(word, 0) | 1 << i
    return len(words), places


def _rouge(pair):
    """Best ROUGE-L F1 over references, the value of rouge_score's rougeL with stemming.

    The longest common subsequence comes from one addition of big integers per token
    (Hyyro 2004), instead of a table in pure Python.
    """
    prediction, best = _words(pair[0]), 0.
    for count, places in map(_reference, pair[1]):
        if not prediction or not count:
            continue
        full = row = (1 << count) - 1
        for word in prediction:
            common = row & places.get(word, 0)
            row = (row + common | row - common) & full
        length = count - row.bit_count()
        precision, recall = length / len(prediction), length / count
        if length:
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


class Evaluator:
    """Generate on the GPU while worker processes score earlier responses."""

    def __init__(self, data_dir, workers=2):
        self.root = Path(data_dir)
        self.pool = ProcessPoolExecutor(workers)
        self.pool.submit(_rouge, ("a", ["a"])).result()  # start the workers now
        self.sets = {}

    def rows(self, path, limit=None):
        key = (str(path), limit)
        if key not in self.sets:
            self.sets[key] = load_rows(self.root / path, limit)
        return self.sets[key]

    def run(self, model, tokenizer, sets, seeds, batch_size, eos=None, ngram=6, dump=None, temperature=1.0):
        """`sets` maps a name to a path or (path, limit, ngram). Returns means, stds and runs.

        All sets and seeds are sampled together. The random stream starts at the first seed.
        """
        jobs, parts, start = {}, {}, 0
        for name, spec in sets.items():
            path, limit, n = spec if isinstance(spec, tuple) else (spec, None, ngram)
            parts[name] = (*self.rows(path, limit), n)
        texts = generate(model, tokenizer, [p for prompts, _, _ in parts.values() for p in prompts], seeds[0],
                         batch_size, ngram=[n for prompts, _, n in parts.values() for _ in prompts], eos=eos,
                         temperature=temperature, copies=len(seeds))
        for name, (prompts, answers, _) in parts.items():
            own = texts[start:start + len(prompts) * len(seeds)]
            start += len(own)
            for k, seed in enumerate(seeds):
                responses = own[k::len(seeds)]
                if dump is not None:
                    Path(dump).mkdir(parents=True, exist_ok=True)
                    (Path(dump) / f"{name}_s{seed}.json").write_text(json.dumps(responses), encoding="utf-8")
                jobs[name, seed] = (self.pool.map(_rouge, list(zip(responses, answers)), chunksize=64),
                                    statistics.mean(len(r.split()) for r in responses))
        result = {}
        for name in sets:
            scores, words = [], []
            for seed in seeds:
                values, length = jobs[name, seed]
                values = list(values)
                scores.append(100 * sum(values) / len(values))
                words.append(length)
            result[name] = {"mean": statistics.mean(scores), "runs": scores,
                            "std": statistics.stdev(scores) if len(scores) > 1 else 0.0,
                            "words": statistics.mean(words)}
        result["avg"] = statistics.mean(result[name]["mean"] for name in sets)
        return result

    def close(self):
        self.pool.shutdown()


def format_result(result):
    cells = [f"{k} {v['mean']:.2f}±{v['std']:.2f}" for k, v in result.items() if isinstance(v, dict)]
    return " | ".join(cells) + f" | avg {result['avg']:.2f}"
