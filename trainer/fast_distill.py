"""Single-GPU trainer for PPD, DSKDv2 and IMPACT with a cached frozen teacher.

The objective is the one in DSKDv2/code/criterions. `tests/test_equivalence.py` checks that
loss and gradients match those criteria. What changes is the cost of a step.

* The teacher is frozen and teacher forced, so its states are computed once.
* Short sequences share a row instead of being padded to 512 tokens.
* Vocabulary logits are computed at response positions only.
* Token alignment is computed once per example and applied with index tensors.
* FP32 master weights and AdamW run on flat tensors, as DeepSpeed ZeRO-1 does.
"""
import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import weakref
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "DSKDv2/code"), str(Path(__file__).resolve().parent)]

import cuda_home  # noqa: F401  before anything that imports deepspeed
import arguments
from criterions.dual_space_kd_v2_with_exact_token_alignment import align_sequences
from criterions.various_divergence import VariousDivergence
from distiller import Distiller
from families import core, embedding_modules, fuse_gelu, no_decay, packed_states
from fast_eval import DEV_SETS, SEEDS, TEST_SETS, Evaluator, format_result, generate
from impact_utils import (
    build_impact_alignment_pairs, calibrate_bi_scores_offline, compute_ppl_layer_scores, compute_vocab_projection,
    load_impact_calib_prompts,
)
from ppd import response_boundaries, shared_indices

MAX_LENGTH, MAX_PROMPT = 512, 256
EPS = 1e-6


@dataclass
class Config:
    student: str = ""
    student_name: str = ""  # public name of the initial student, written into the stored checkpoints
    teacher: str = ""
    student_type: str = "gpt2"  # gpt2 | opt | tinyllama
    teacher_type: str = "qwen"  # qwen | mistral
    data: str = ""
    extra: str = ""  # further training examples, such as the teacher's own responses from app.branch
    out: str = ""
    method: str = "ppd"  # base | ppd | impact
    mode: str = "paired"  # paired | multiscale | single | separate
    window: int = 2  # consecutive increments that share one cosine in mode "paired"
    scope: str = "response"  # response | prompt | full: where PPD looks for shared boundaries
    weight: float = 0.25
    segments: float = 0.0  # weight of PPD's likelihood term on segments that token alignment misses
    segment_objective: str = ""  # divergence of that term, `objective` when empty
    layers: int = 6  # number K of teacher layers
    select: str = "BI"  # BI | BI-uniform | PPL | first | last | random | all: how they are chosen, see select_pairs
    layer_pairs: str = ""  # "12-6,16-8" aligns these teacher and student layers with equal weights instead
    tau: float = 2.0
    ridge: float = 1.0
    projection: str = "vocab"  # vocab (IMPACT's ridge map) | procrustes | ridge | random, see calibrate_projections
    calibration: int = 1024  # training examples used to fit the two state-based maps
    kd_rate: float = 0.8
    kd_temperature: float = 2.0
    objective: str = "forward_kl"
    skew: float = 0.1
    unknown: str = "eos"  # eos | drop | first: label of teacher tokens the student lacks
    harden: bool = False  # distill only the teacher's first choice, to measure what its distribution adds
    on_policy: float = 0.0  # share of microbatches whose KD and alignment use the student's responses
    on_policy_after: int = 1  # epochs on reference responses only
    lr: float = 5e-4
    projector_lr: float = 5e-4
    schedule: str = "cosine"  # cosine | constant
    average: str = ""  # exponents of the weight averages to evaluate, such as "1,4", see FlatAdamW
    freeze_embeddings: bool = False  # keep the pretrained token and position embeddings of the student
    lora: int = 0  # rank of LoRA on the student's attention input, 0 trains the weights themselves
    lora_alpha: int = 8
    lora_dropout: float = 0.1
    weight_decay: float = 0.01
    clip: float = 1.0
    epochs: int = 20
    batch: int = 8
    accumulation: int = 1
    seed: int = 10
    data_seed: int = -1  # -1 follows `seed`
    train_limit: int = 0
    max_steps: int = 0
    dev_start: int = 1
    dev_every: int = 1
    dev_limit: int = 0
    eval_batch: int = 256
    cache: str = "auto"  # auto | cuda | cpu: where teacher states are kept
    reserve_gb: float = 4.0  # GPU memory left for the student when cache is auto
    final_dev_seeds: int = 3
    test: bool = True
    keep: bool = True  # store the best checkpoint with the results
    save_every: int = 5
    diagnose: int = 0
    log_every: int = 200
    log_steps: bool = True  # write every loss term of every step to steps.jsonl


def reference_args(cfg, criterion=None, dtype="bf16"):
    """Arguments accepted by the original Distiller and criteria."""
    parser = argparse.ArgumentParser()
    for add in (arguments.add_model_args, arguments.add_runtime_args, arguments.add_data_args,
                arguments.add_hp_args, arguments.add_gen_args, arguments.add_peft_args,
                Distiller.add_distiller_args):
        add(parser)
    args = parser.parse_args([])
    default = {"base": "dual_space_kd_v2_with_eta", "ppd": "dual_space_kd_v2_ppd",
               "impact": "dual_space_kd_v2_impact"}[cfg.method]
    args.__dict__.update(
        model_path=cfg.student, teacher_model_path=cfg.teacher, model_type=cfg.student_type,
        teacher_model_type=cfg.teacher_type, model_dtype=dtype, criterion=criterion or default,
        data_dir=cfg.data, init_t2s_projector=True, init_s2t_projector=True, topk_vocab=-1,
        kd_rate=cfg.kd_rate, kd_temperature=cfg.kd_temperature, kd_objective=cfg.objective,
        skew_lambda=cfg.skew, ppd_lambda=cfg.weight, ppd_mode=cfg.mode, impact_lambda=cfg.weight,
        impact_top_k=cfg.layers, impact_bi_tau=cfg.tau, impact_lambda_reg=cfg.ridge,
        lr=cfg.lr, projector_lr=cfg.projector_lr, weight_decay=cfg.weight_decay, seed=cfg.seed,
        peft="lora" if cfg.lora else None, peft_lora_r=cfg.lora, peft_lora_alpha=cfg.lora_alpha,
        peft_lora_dropout=cfg.lora_dropout,
        max_length=MAX_LENGTH, max_prompt_length=MAX_PROMPT, do_train=True,
    )
    return args


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------

def _ranges(lengths):
    return np.concatenate([[0], np.cumsum(np.asarray(lengths, dtype=np.int64))])


def _interpolation(points, offsets):
    """Teacher prefix rows and coefficient for IMPACT's linear boundary interpolation.

    Prefix row j is the state after j teacher tokens (row 0 is the zero state).
    Mirrors impact_utils._get_teacher_boundary_state, including its order of tests.
    """
    low, high, alpha = [], [], []
    for c in points:
        if not offsets or c <= offsets[0][0]:
            a, b, x = 0, 0, 0.
        elif c >= offsets[-1][1]:
            a, b, x = len(offsets), len(offsets), 0.
        else:
            a, b, x = len(offsets), len(offsets), 0.
            for j, (start, end) in enumerate(offsets):
                if c == start:
                    a, b = j, j
                    break
                if c == end:
                    a, b = j + 1, j + 1
                    break
                if start < c < end:
                    a, b, x = j, j + 1, (c - start) / (end - start)
                    break
        low.append(a)
        high.append(b)
        alpha.append(x)
    return low, high, alpha


def prompt_boundaries(student_offsets, teacher_offsets):
    """Shared boundaries inside a prompt, as far as both truncated prompts reach."""
    ends = [response_boundaries(offsets, 0, MAX_PROMPT + 1) for offsets in (student_offsets, teacher_offsets)]
    return shared_indices(*ends).numpy()


def unaligned_segments(bounds, aligned, prompt, count):
    """Token ranges between consecutive shared response boundaries that hold an unaligned token.

    Both models generate the same text there with different tokens. A row holds the first
    token and the end of the range for the student, then for the teacher.
    """
    if len(bounds) < 2:
        return np.zeros((0, 4), dtype=np.int64)
    missed = np.ones(count + 1, dtype=np.int64)
    missed[np.asarray(aligned, dtype=np.int64)] = 0
    before = np.concatenate([[0], np.cumsum(missed)])
    ranges = np.stack([bounds[:-1, 0] + 1, bounds[1:, 0] + 1, bounds[:-1, 1] + 1, bounds[1:, 1] + 1], 1)
    return ranges[before[ranges[:, 1] - prompt] > before[ranges[:, 0] - prompt]]


class Examples:
    """Token ids and every index the losses need, computed once per example."""

    def __init__(self, prompts, responses, student_tok, teacher_tok, impact=False, finished=None,
                 scope="response"):
        self.rows = []
        finished = [True] * len(prompts) if finished is None else finished
        sp = student_tok(prompts, add_special_tokens=False, return_offsets_mapping=True)
        tp = teacher_tok(prompts, add_special_tokens=False, return_offsets_mapping=True)
        prompt_offsets = list(zip(sp["offset_mapping"], tp["offset_mapping"]))
        sp, tp = sp["input_ids"], tp["input_ids"]
        sr = student_tok(responses, add_special_tokens=False, return_offsets_mapping=True)
        tr = teacher_tok(responses, add_special_tokens=False, return_offsets_mapping=True)
        if impact:
            texts = [p + r for p, r in zip(prompts, responses)]
            so = student_tok(texts, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            to = teacher_tok(texts, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        for i in range(len(prompts)):
            ps, pt = sp[i][:MAX_PROMPT], tp[i][:MAX_PROMPT]
            tail_s = [student_tok.eos_token_id] if finished[i] else []
            tail_t = [teacher_tok.eos_token_id] if finished[i] else []
            s = (ps + sr["input_ids"][i] + tail_s)[:MAX_LENGTH]
            t = (pt + tr["input_ids"][i] + tail_t)[:MAX_LENGTH]
            at, as_ = align_sequences(
                teacher_tok.convert_ids_to_tokens(t[len(pt):]),
                student_tok.convert_ids_to_tokens(s[len(ps):]), student_tok, teacher_tok,
            )
            bounds = shared_indices(
                response_boundaries(sr["offset_mapping"][i], len(ps), MAX_LENGTH),
                response_boundaries(tr["offset_mapping"][i], len(pt), MAX_LENGTH),
            ).numpy()
            # Positions beyond a truncated input have no state. This only happens without EOS.
            bounds = bounds[(bounds[:, 0] < len(s) - 1) & (bounds[:, 1] < len(t) - 1)]
            segments = unaligned_segments(bounds, as_, len(ps), len(s) - len(ps))
            if scope != "response":
                inside = prompt_boundaries(*prompt_offsets[i])
                if max(len(sp[i]), len(tp[i])) > MAX_PROMPT:
                    # The two prompts end at different texts, so no increment may cross into the response.
                    bounds = inside if scope == "prompt" else bounds
                else:
                    inside = inside[inside[:, 0] < len(ps) - 1]
                    bounds = np.concatenate([inside, bounds[:1] if scope == "prompt" else bounds])
            row = {
                "s": np.asarray(s, dtype=np.int64), "t": np.asarray(t, dtype=np.int64), "ps": len(ps),
                "align_s": np.asarray(as_, dtype=np.int64),
                "align_t": np.asarray(at, dtype=np.int64) + len(pt) - 1,
                "bound_s": bounds[:, 0], "bound_t": bounds[:, 1], "segments": segments,
            }
            if impact:
                offsets = to[i][:MAX_LENGTH][:len(t) - 1]
                spans = so[i][:MAX_LENGTH][:len(s) - 1]
                ends = _interpolation([b for _, b in spans], offsets)
                starts = _interpolation([a for a, _ in spans], offsets)
                row["interp"] = (ends, starts)
                row["spans"] = len(spans)
            self.rows.append(row)
        self.align = _ranges([len(r["align_s"]) for r in self.rows])
        self.bound = _ranges([len(r["bound_s"]) for r in self.rows])
        self.segment = _ranges([len(r["segments"]) for r in self.rows])
        self.token = _ranges([len(r["s"]) - 1 for r in self.rows])

    def __len__(self):
        return len(self.rows)


# ---------------------------------------------------------------------------
# Frozen teacher
# ---------------------------------------------------------------------------

def forward_padded(model, sequences, device, hidden_states):
    """Hidden states for right-padded inputs. The last id of each sequence is only a label."""
    width = max(map(len, sequences)) - 1
    ids = torch.zeros(len(sequences), width, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for b, x in enumerate(sequences):
        ids[b, :len(x) - 1] = torch.from_numpy(x[:-1])
        mask[b, :len(x) - 1] = 1
    net = core(model)
    body = net.transformer if hasattr(net, "transformer") else net.base_model
    return body(input_ids=ids.to(device), attention_mask=mask.to(device),
                output_hidden_states=hidden_states, use_cache=False)


@torch.no_grad()
def calibrate_projections(kind, student, teacher, examples, pairs, device, count, batch=16):
    """One fixed map per selected layer, fitted on increments at shared response boundaries.

    The vocabulary map is fitted on input embeddings. On real states its image is almost
    orthogonal to the student's increments (cosine 0.07 at layer 1, 0.00 at layer 16+).
    With T and S the teacher and student increments of the initial student:

    * procrustes: the semi-orthogonal W that maximizes <T W, S>, from the SVD of T'S. It
      rotates teacher increments into the student basis and keeps their geometry.
    * ridge: least squares, T W ~ S. It keeps only what S already expresses.
    """
    student.eval()
    rows = [r for r in examples.rows[:count] if len(r["bound_s"]) > 1]
    cross, gram = [0.] * len(pairs), [0.] * len(pairs)
    for a in range(0, len(rows), batch):
        part = rows[a:a + batch]
        hs = forward_padded(student, [r["s"] for r in part], device, True).hidden_states
        ht = forward_padded(teacher, [r["t"] for r in part], device, True).hidden_states
        for k, (l, m, _) in enumerate(pairs):
            for b, r in enumerate(part):
                ds = hs[m][b, torch.from_numpy(r["bound_s"]).to(device)].float().diff(dim=0)
                dt = ht[l][b, torch.from_numpy(r["bound_t"]).to(device)].float().diff(dim=0)
                cross[k] = cross[k] + dt.T @ ds
                if kind == "ridge":
                    gram[k] = gram[k] + dt.T @ dt
    maps = []
    for c, g in zip(cross, gram):
        if kind == "procrustes":
            u, _, vh = torch.linalg.svd(c, full_matrices=False)
            maps.append(u @ vh)
        else:
            g.diagonal().add_(1e-2 * g.diagonal().mean())
            maps.append(torch.linalg.solve(g, c))
    return maps


class TeacherCache:
    """Final states at aligned tokens, projected increments at the selected layers, and the
    log-likelihood of the segments that token alignment misses.

    `projections` holds one [d_T, d_S] matrix per selected layer.
    """

    @torch.no_grad()
    def __init__(self, examples, teacher, projections, pairs, method, device, where, dtype,
                 budget=16384):
        self.device = device
        width = teacher.config.hidden_size
        rows = {"base": 0, "ppd": int(examples.bound[-1]), "impact": int(examples.token[-1])}[method]
        options = {"dtype": dtype, "device": where}
        self.final = torch.empty(int(examples.align[-1]), width, **options)
        self.segment = torch.zeros(int(examples.segment[-1]), device=device)
        self.delta = None
        if rows:
            self.delta = torch.zeros(rows, len(pairs), projections[0].size(1), **options)
        order = sorted(range(len(examples)), key=lambda i: -len(examples.rows[i]["t"]))
        start = 0
        while start < len(order):
            longest = len(examples.rows[order[start]]["t"]) - 1
            chunk = order[start:start + max(1, budget // max(longest, 1))]
            start += len(chunk)
            self._run(examples, chunk, longest, teacher, projections, pairs, method)

    def _run(self, examples, chunk, longest, teacher, projections, pairs, method):
        rows = [examples.rows[i] for i in chunk]
        states = forward_padded(teacher, [r["t"] for r in rows], self.device, method != "base")
        last = states.last_hidden_state.reshape(-1, states.last_hidden_state.size(-1))
        take = np.concatenate([b * longest + r["align_t"] for b, r in enumerate(rows)])
        put = np.concatenate([np.arange(examples.align[i], examples.align[i + 1]) for i in chunk])
        self._store(self.final, put, last[torch.from_numpy(take).to(self.device)])
        self._likelihoods(examples, chunk, longest, last, teacher.lm_head)
        if method == "ppd":
            take = np.concatenate([b * longest + r["bound_t"] for b, r in enumerate(rows)])
            put = np.concatenate([np.arange(examples.bound[i], examples.bound[i + 1]) for i in chunk])
            first = np.concatenate([np.arange(len(r["bound_t"])) == 0 for r in rows])
            index = torch.from_numpy(take).to(self.device)
            start = torch.from_numpy(first).to(self.device)
            layers = []
            for (layer, _, _), projection in zip(pairs, projections):
                s = states.hidden_states[layer]
                s = s.reshape(-1, s.size(-1))[index].float() @ projection
                layers.append((s - s.roll(1, 0)).masked_fill(start[:, None], 0))
            self._store(self.delta, put, torch.stack(layers, 1))
        elif method == "impact":
            for b, (i, r) in enumerate(zip(chunk, rows)):
                (eh, ex), (sl, sh, sx) = r["interp"][0][1:], r["interp"][1]
                el = r["interp"][0][0]
                count, n = r["spans"], len(r["t"]) - 1
                weights = torch.tensor([ex, sx], device=self.device, dtype=torch.float32)[..., None]
                index = torch.tensor([el, eh, sl, sh], device=self.device)
                layers = []
                for (layer, _, _), projection in zip(pairs, projections):
                    s = states.hidden_states[layer][b, :n].float() @ projection
                    s = torch.cat([s.new_zeros(1, s.size(1)), s])
                    end = (1 - weights[0]) * s[index[0]] + weights[0] * s[index[1]]
                    begin = (1 - weights[1]) * s[index[2]] + weights[1] * s[index[3]]
                    layers.append(end - begin)
                base = int(examples.token[i])
                self._store(self.delta, np.arange(base, base + count), torch.stack(layers, 1))

    def _likelihoods(self, examples, chunk, longest, last, head, size=512):
        tokens = [(b * longest + p - 1, examples.rows[i]["t"][p], examples.segment[i] + k)
                  for b, i in enumerate(chunk)
                  for k, (start, end) in enumerate(examples.rows[i]["segments"][:, 2:])
                  for p in range(start, end)]
        if tokens:
            at, label, row = torch.from_numpy(np.array(tokens)).to(self.device).T
            for a in range(0, len(at), size):
                part = slice(a, a + size)
                value = torch.log_softmax(head(last[at[part]]), -1, dtype=torch.float32)
                self.segment.index_add_(0, row[part], value.gather(1, label[part, None]).squeeze(1))

    def _store(self, target, rows, values):
        target[torch.from_numpy(rows).to(target.device)] = values.to(target.device, target.dtype)

    def fetch(self, name, index, device_index):
        """Rows on the training device. `index` is the same index on the CPU."""
        source = getattr(self, name)
        if source.device == device_index.device:
            return source[device_index]
        rows = source[index]
        return rows.pin_memory().to(device_index.device, non_blocking=True)

    def gigabytes(self):
        tensors = [x for x in (self.final, self.delta) if x is not None]
        return sum(x.numel() * x.element_size() for x in tensors) / 1e9


class Rollouts:
    """Responses sampled from the student at the start of an epoch, with their teacher states.

    DSKDv2 samples a microbatch right before it is used. Sampling once per epoch costs one
    batched pass instead. Boundaries and alignments come from the sampled text itself.
    """

    def __init__(self, cfg, distiller, projections, pairs, device):
        self.cfg, self.projections, self.pairs, self.device = cfg, projections, pairs, device
        self.student, self.teacher = distiller.student_model, distiller.teacher_model
        self.tokenizers = distiller.student_tokenizer, distiller.teacher_tokenizer
        self.clear()

    def clear(self):
        self.examples, self.cache = None, None
        free_memory()

    def refresh(self, epoch, prompts):
        """Sample one response for each prompt."""
        self.clear()
        seed = 1000 * (self.cfg.seed + 1) + epoch
        texts, finished = generate(self.student, self.tokenizers[0], prompts, seed, self.cfg.eval_batch,
                                   ngram=0, raw=True)
        free_memory()
        self.examples = Examples(prompts, texts, *self.tokenizers, impact=self.cfg.method == "impact",
                                 finished=finished, scope=self.cfg.scope)
        self.cache = TeacherCache(self.examples, self.teacher, self.projections, self.pairs, self.cfg.method,
                                  self.device, self.device, torch.bfloat16)


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class _Precomputed(torch.autograd.Function):
    """Return `value` in the forward pass and `value * grad` in the backward pass."""

    @staticmethod
    def forward(ctx, x, grad, value):
        ctx.save_for_backward(grad)
        return value.clone()

    @staticmethod
    def backward(ctx, out):
        return ctx.saved_tensors[0] * out, None, None


@torch.no_grad()
def cross_entropy(logits, target, weight):
    """Weighted sum of -log p(target) over rows, and its gradient for `logits` in FP32."""
    grad = torch.log_softmax(logits, -1, dtype=torch.float32)
    loss = -(grad.gather(1, target[:, None]).squeeze(1) * weight).sum()
    grad.exp_().mul_(weight[:, None])
    grad.scatter_add_(1, target[:, None], -weight[:, None])
    return loss, grad


def one_hot_logits(like, index, value=100.):
    """Logits whose softmax puts all the probability on `index`."""
    return torch.zeros_like(like).scatter_(1, index[:, None], value)


def segment_divergence(kind, skew, student, teacher):
    """Divergence between two Bernoulli variables given their log-probabilities.

    The event is "the model writes exactly this segment after this prefix".
    """
    def complement(log_p):  # log(1 - p)
        return torch.log(-torch.expm1(log_p))

    limit = -1e-6  # keeps both events possible
    q, p = student.clamp_max(limit), teacher.clamp_max(limit)
    log_q, log_p = torch.stack([q, complement(q)]), torch.stack([p, complement(p)])
    if kind.startswith("skewed"):
        own, other = (log_q, log_p) if kind == "skewed_reverse_kl" else (log_p, log_q)
        mix = torch.logaddexp(own + math.log(skew), other + math.log1p(-skew))
    else:
        own, mix = (log_q, log_p) if kind == "reverse_kl" else (log_p, log_q)
    return (own.exp() * (own - mix)).sum(0)


class Divergence:
    """The KD divergences of VariousDivergence with closed-form gradients.

    Autograd needs about forty passes over a [tokens, 152k] FP32 matrix per step and
    dominated the step time. With q = softmax(z), dL/dz = q * (g - <q, g>) for g = dL/dq.
    """

    def __init__(self, cfg):
        self.kind, self.t, self.skew = cfg.objective, cfg.kd_temperature, cfg.skew
        self.reference = VariousDivergence(reference_args(cfg)).dist_func

    @torch.no_grad()
    def __call__(self, student, teacher, weight):
        """Weighted sum over rows, and its gradient for the `student` logits."""
        if self.kind not in ("forward_kl", "reverse_kl", "skewed_forward_kl", "skewed_reverse_kl"):
            with torch.enable_grad():
                student = student.detach().requires_grad_()
                loss = (self.reference(student, teacher, None, reduction="none") * weight).sum()
                return loss.detach(), torch.autograd.grad(loss, student)[0]
        lq = torch.log_softmax(student / self.t, -1, dtype=torch.float32)
        lp = torch.log_softmax(teacher / self.t, -1, dtype=torch.float32)
        if self.kind == "forward_kl":
            p = lp.exp()
            row = lp.sub_(lq).mul_(p).sum(-1)
            grad = lq.exp_().sub_(p)
        elif self.kind == "reverse_kl":
            q = lq.exp()
            grad = lq.sub_(lp)
            row = torch.mul(q, grad, out=lp).sum(-1)
            grad.sub_(row[:, None]).mul_(q)
        else:
            q, p = lq.exp(), lp.exp()
            forward = self.kind == "skewed_forward_kl"
            mix = torch.lerp(q, p, self.skew) if forward else torch.lerp(p, q, self.skew)
            mix.clamp_min_(torch.finfo(torch.float32).tiny)
            if forward:
                row = lp.sub_(mix.log()).mul_(p).sum(-1)
                grad = p.div_(mix).mul_(self.skew - 1)
            else:
                grad = lq.sub_(mix.log())
                row = (q * grad).sum(-1)
                grad.sub_(mix.reciprocal_().mul_(q), alpha=self.skew)
            grad.sub_((q * grad).sum(-1, keepdim=True)).mul_(q)
        grad.mul_(weight[:, None])
        return (row * weight).sum(), grad.to(student.dtype).div_(self.t)


def token_map(student_tok, teacher_tok, size, unknown):
    """Student id for every teacher prediction.

    Both tokenizers write a token as the same byte-level string. The teacher also has
    strings the student lacks, such as ".\\n". `unknown` selects their label.

    * eos: what the reference criterion does. GPT-2 resolves unknown strings to its
      unknown token, which is <|endoftext|>, so the student learns to stop there.
    * drop: no KD at these positions.
    * first: the first student token of the same text, "." in the example.
    """
    vocab, bpe = student_tok.get_vocab(), student_tok.backend_tokenizer.model
    table = torch.full((size,), -100, dtype=torch.long)
    special = set(teacher_tok.all_special_ids) | set(teacher_tok.get_added_vocab().values())
    for index, token in enumerate(teacher_tok.convert_ids_to_tokens(range(min(size, len(teacher_tok))))):
        if token is None:
            continue
        if token in vocab:
            table[index] = vocab[token]
        elif unknown == "eos" and student_tok.unk_token_id is not None:
            table[index] = student_tok.unk_token_id
        elif unknown == "first" and index not in special:
            pieces = bpe.tokenize(token)
            if pieces:
                table[index] = pieces[0].id
    table[teacher_tok.eos_token_id] = student_tok.eos_token_id
    return table


def pack(lengths):
    """Place sequences in rows as wide as the longest one (first fit, longest first).

    Returns the row and the first column of each sequence, and the shape of the batch. With 32
    Dolly examples the student sees a third of the positions that plain padding needs.
    """
    width, used, place = max(lengths), [], [None] * len(lengths)
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        row = next((r for r, taken in enumerate(used) if taken + lengths[i] <= width), len(used))
        if row == len(used):
            used.append(0)
        place[i] = row, used[row]
        used[row] += lengths[i]
    return place, (len(used), width)


class Objective:
    def __init__(self, cfg, distiller, examples, pairs, device, chunk=256):
        self.cfg, self.examples, self.device, self.chunk = cfg, examples, device, chunk
        self.student = distiller.student_model
        self.t2s = distiller.t2s_projector
        self.teacher_head = distiller.teacher_model.lm_head
        self.overlap = distiller.student_overlap_token_ids
        self.pinv = distiller.part_teacher_head_pinv
        self.divergence = Divergence(cfg)
        self.table = token_map(distiller.student_tokenizer, distiller.teacher_tokenizer,
                               self.teacher_head.weight.size(0), cfg.unknown).to(device)
        self.pairs = pairs
        self.layer_weights = torch.tensor([w for _, _, w in pairs], device=device, dtype=torch.float32)
        self.rng = random.Random(cfg.seed + 1000)
        self.pad = distiller.student_tokenizer.eos_token_id

    def collate(self, indices, cache, stride=1, examples=None):
        """Inputs of one microbatch. All integers move to the device in one transfer.

        Without a teacher cache the batch only supports the cross-entropy.
        """
        ex, cfg = examples or self.examples, self.cfg
        method = cfg.method if cache is not None else "base"
        rows = [ex.rows[i] for i in indices]
        place, shape = pack([len(r["s"]) - 1 for r in rows])
        ids, position = np.full(shape, self.pad, dtype=np.int64), np.zeros(shape, dtype=np.int64)
        owner = np.full(shape, -1, dtype=np.int64)  # example of each position, -1 for padding
        parts = {k: [] for k in ("label_at", "label", "align_at", "align_row", "aux_at", "aux_row",
                                 "aux_prev", "aux_prev1", "aux_ok", "aux_step", "aux_b",
                                 "seg_at", "seg_id", "seg_row")}
        seen = offset = count = 0
        for b, (i, r) in enumerate(zip(indices, rows)):
            n, (row, column) = len(r["s"]) - 1, place[b]
            here, start = (row, slice(column, column + n)), row * shape[1] + column
            ids[here], position[here], owner[here] = r["s"][:-1], np.arange(n), b
            labels = r["s"][r["ps"]:]
            parts["label_at"].append(start + np.arange(r["ps"] - 1, n))
            parts["label"].append(labels)
            parts["align_at"].append(seen + r["align_s"])
            parts["align_row"].append(np.arange(ex.align[i], ex.align[i + 1]))
            if cfg.segments:
                spans = r["segments"][:, :2] - r["ps"]
                lengths = spans[:, 1] - spans[:, 0]
                parts["seg_at"].append(seen + np.concatenate([np.arange(*x) for x in spans] or [lengths]))
                parts["seg_id"].append(count + np.repeat(np.arange(len(spans)), lengths))
                parts["seg_row"].append(np.arange(ex.segment[i], ex.segment[i + 1]))
                count += len(spans)
            seen += len(labels)
            if method == "base":
                continue
            if method == "ppd":
                at, base = r["bound_s"], ex.bound[i]
            else:
                at, base = np.arange(n), ex.token[i]
            m = len(at)
            step = stride if m >= 2 * stride + 1 else 1
            j = np.arange(m)
            first = {"single": 1, "paired": cfg.window}.get(cfg.mode, 2) * step
            parts["aux_at"].append(start + at)
            parts["aux_row"].append(base + j)
            parts["aux_prev"].append(offset + np.maximum(j - step, 0))
            parts["aux_prev1"].append(offset + np.maximum(j - 1, 0))
            parts["aux_ok"].append(j >= first if method == "ppd" else j == 0)
            parts["aux_step"].append(np.full(m, step))
            parts["aux_b"].append(np.full(m, b))
            offset += m
        arrays = {"ids": ids.reshape(-1), "position": position.reshape(-1), "owner": owner.reshape(-1)}
        arrays.update({k: np.concatenate(v).astype(np.int64) for k, v in parts.items() if v})
        host = flat = torch.from_numpy(np.concatenate(list(arrays.values())))
        if self.device.type == "cuda":
            flat = flat.pin_memory().to(self.device, non_blocking=True)
        sizes = [a.size for a in arrays.values()]
        batch, host = dict(zip(arrays, flat.split(sizes))), dict(zip(arrays, host.split(sizes)))
        batch.update({k: batch[k].view(shape) for k in ("ids", "position", "owner")})
        batch["size"], batch["stride"] = len(rows), stride
        if cache is not None:
            batch["teacher"] = cache.fetch("final", host["align_row"], batch["align_row"])
            if cfg.segments:
                batch["segment"] = cache.segment[batch["seg_row"]]
        if method != "base":
            delta = cache.fetch("delta", host["aux_row"], batch["aux_row"])
            batch["delta"] = delta.float().transpose(0, 1)
        return batch

    def __call__(self, batch, denominator, reference=True, distill=True):
        """Return the base loss, the alignment loss (before its weight) and scalars to log.

        `reference` selects the cross-entropy on the labels, `distill` the terms that use
        the teacher. An on-policy step computes them on different responses.
        """
        cfg = self.cfg
        states = packed_states(self.student, batch["ids"], batch["position"], batch["owner"])
        hidden = states[-1].reshape(-1, states[-1].size(-1))[batch["label_at"]]
        logits = self.student.lm_head(hidden)
        value, others, info = logits.new_zeros((), dtype=torch.float32), 0., {}
        if reference:
            weight = torch.full_like(batch["label"], 1, dtype=torch.float32) / denominator
            info["ce"], grad = cross_entropy(logits, batch["label"], weight)  # logged even when it is not trained
            value, grad = info["ce"] * (1 - cfg.kd_rate), grad.mul_(1 - cfg.kd_rate)
        else:
            grad = torch.zeros_like(logits, dtype=torch.float32)
        if distill:
            kd, others, more, unit = self.dual_space(hidden, logits, grad, batch)
            value = value + kd
            info.update(more)
            if cfg.segments:
                seg = self.segments(logits, grad, batch, unit * cfg.segments)
                value = value + seg
                info["seg"] = seg / cfg.kd_rate / cfg.segments
        base = _Precomputed.apply(logits, grad.to(logits.dtype), value) + others
        aux = base.new_zeros(())
        if distill and cfg.method != "base":
            aux = (self.paired if cfg.method == "ppd" else self.increments)(states, batch)
            info["aux"] = aux.detach()
        return base, aux, info

    def dual_space(self, hidden, logits, grad, batch):
        """DualSpaceKDV2WithETA.compute_dual_space_kd_loss_with_eta on aligned tokens only.

        Adds the gradient of the student-space term to `grad` and returns that term, the
        sum of the two other terms, scalars to log and the weight of one aligned token.
        All terms include the KD rate.
        """
        rate, teacher, at = self.cfg.kd_rate, batch["teacher"], batch["align_at"]
        head = self.student.lm_head.weight.detach()
        with torch.no_grad():
            teacher_logits = self.teacher_head(teacher)
            label = self.table[teacher_logits.argmax(-1)]
            valid = label.ne(-100)
            unit = rate / valid.sum().clamp_min(1)
            share = valid * unit
            to_teacher = head.t()[:, self.overlap] @ self.pinv
            if self.cfg.harden:
                teacher_logits = one_hot_logits(teacher_logits, teacher_logits.argmax(-1))
        t2s_logits = self.t2s(teacher) @ head.t()
        ce, ce_grad = cross_entropy(t2s_logits, label.clamp_min(0), share)
        with torch.no_grad():
            agree = t2s_logits.argmax(-1).eq(label) & valid
            target = one_hot_logits(t2s_logits, label.clamp_min(0)) if self.cfg.harden else t2s_logits
            t2s, t2s_grad = self.divergence(logits[at], target, agree * (rate / agree.sum().clamp_min(1e-3)))
            grad.index_add_(0, at, t2s_grad.float())
        projected = hidden[at] @ to_teacher
        s2t, s2t_grad = 0., torch.empty_like(projected)
        with torch.no_grad():
            for a in range(0, len(at), self.chunk):
                part = slice(a, a + self.chunk)
                value, g = self.divergence(self.teacher_head(projected[part]), teacher_logits[part], share[part])
                s2t = s2t + value
                s2t_grad[part] = g @ self.teacher_head.weight
        info = {"t2s": t2s / rate, "t2s_ce": ce / rate, "s2t": s2t / rate, "agree": agree.sum() / valid.sum()}
        others = (_Precomputed.apply(t2s_logits, ce_grad.to(t2s_logits.dtype), ce)
                  + _Precomputed.apply(projected, s2t_grad, s2t))
        return t2s, others, info, unit

    def segments(self, logits, grad, batch, unit):
        """PPD's likelihood term: what the two models say about the text between two prefixes.

        Exact token alignment skips a segment when the tokenizers split it differently. The
        probability of the whole segment is still comparable. Every segment weighs as much
        as one aligned token. Adds the gradient to `grad`.
        """
        at = batch["seg_at"]
        if not len(at):
            return logits.new_zeros((), dtype=torch.float32)
        rows, label = logits[at], batch["label"][at]
        with torch.no_grad():
            token = torch.log_softmax(rows, -1, dtype=torch.float32).gather(1, label[:, None]).squeeze(1)
        own = torch.zeros_like(batch["segment"]).index_add_(0, batch["seg_id"], token).requires_grad_()
        with torch.enable_grad():
            kind = self.cfg.segment_objective or self.cfg.objective
            loss = segment_divergence(kind, self.cfg.skew, own, batch["segment"]).sum() * unit
            slope, = torch.autograd.grad(loss, own)
        _, change = cross_entropy(rows, label, -slope[batch["seg_id"]])
        grad.index_add_(0, at, change)
        return loss.detach()

    def _student_rows(self, states, at):
        return torch.stack([states[m].reshape(-1, states[m].size(-1))[at] for _, m, _ in self.pairs])

    def _average(self, distance, keep, batch):
        """Mean per example, then over the batch, then over layers with BI weights."""
        shape = (len(self.pairs), batch["size"])
        index = batch["aux_b"].expand_as(distance)
        total = distance.new_zeros(shape).scatter_add(1, index, distance.masked_fill(~keep, 0))
        count = distance.new_zeros(shape).scatter_add(1, index, keep.float())
        return (self.layer_weights[:, None] * total / count.clamp_min(1)).mean(1).sum()

    def paired(self, states, batch):
        """ppd.prefix_terms on concatenated examples, for all layers at once."""
        mode, prev = self.cfg.mode, batch["aux_prev"]
        s = self._student_rows(states, batch["aux_at"]).float()
        ds, dt = s - s[:, prev], batch["delta"]
        if batch["stride"] == 2:
            dt = dt + dt[:, batch["aux_prev1"]] * batch["aux_step"].eq(2)[None, :, None]

        def pool(values):
            total, at = values, prev
            for _ in range({"paired": self.cfg.window, "multiscale": 2}.get(mode, 1) - 1):
                total, at = total + values[:, at], prev[at]
            return total

        dot = pool((ds * dt).sum(-1))
        energy_s, energy_t = pool(ds.square().sum(-1)), pool(dt.square().sum(-1))
        norm = energy_s.clamp_min(EPS ** 2).sqrt() * energy_t.clamp_min(EPS ** 2).sqrt()
        distance = 1 - (dot / norm).clamp(-1, 1)
        if mode == "separate":
            distance = 0.5 * (distance + distance[:, prev])
            energy_t = energy_t + energy_t[:, prev]
        keep = batch["aux_ok"].bool()[None] & (energy_t > EPS ** 2)
        return self._average(distance, keep, batch)

    def increments(self, states, batch):
        """impact_utils.compute_impact_loss with precomputed interpolated teacher increments."""
        s = self._student_rows(states, batch["aux_at"])
        before = s[:, batch["aux_prev1"]].masked_fill(batch["aux_ok"].bool()[None, :, None], 0)
        distance = 1 - F.cosine_similarity((s - before).float(), batch["delta"], dim=-1, eps=EPS)
        return self._average(distance, torch.ones_like(distance, dtype=torch.bool), batch)


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

class FlatAdamW:
    """AdamW on flat FP32 masters of BF16 parameters, with global norm clipping.

    `averages` are exponents g. Each keeps a running average of the iterates in which step t
    has a weight proportional to t^g, so its width scales with the length of training
    (g = 0 is the plain mean, larger values favour the end).

    torch._foreach_norm, which clip_grad_norm_ uses, counts elements with 32 bits in torch 2.6. Beyond 2^31 elements
    it silently reads other memory, and the gradient is clipped by a wrong factor. So no flat tensor gets more than
    LIMIT elements. OPT-2.7B needs several.
    """
    LIMIT = 2 ** 30

    def __init__(self, groups, total_steps, clip, lr_min=1e-7, schedule="cosine", averages=()):
        self.flat, self.grad, masters = [], [], []
        for params, lr, decay in self.split(groups):
            size = sum(p.numel() for p in params)
            flat = torch.empty(size, dtype=params[0].dtype, device=params[0].device)
            grad, offset = torch.zeros_like(flat), 0
            for p in params:
                part = slice(offset, offset + p.numel())
                flat[part].copy_(p.data.reshape(-1))
                p.data = flat[part].view_as(p)
                p.grad = grad[part].view_as(p)
                offset += p.numel()
            self.flat.append(flat)
            self.grad.append(grad)
            master = torch.nn.Parameter(flat.to(torch.float32, copy=True))
            masters.append({"params": [master], "lr": lr, "weight_decay": decay})
        self.base = [g["lr"] for g in masters]
        self.optimizer = torch.optim.AdamW(masters, fused=flat.device.type == "cuda")
        self.total, self.clip, self.lr_min, self.steps = total_steps, clip, lr_min, 0
        self.schedule = schedule
        self.averages = {g: [m.detach().clone() for m in self.masters()] for g in averages}

    def split(self, groups):
        """The same groups, cut into parts of at most LIMIT elements."""
        for params, lr, decay in groups:
            part, size = [], 0
            for p in params:
                if part and size + p.numel() > self.LIMIT:
                    yield part, lr, decay
                    part, size = [], 0
                part, size = [*part, p], size + p.numel()
            yield part, lr, decay

    def masters(self):
        return [g["params"][0] for g in self.optimizer.param_groups]

    def step(self):
        masters = self.masters()
        for master, grad in zip(masters, self.grad):
            master.grad = grad.float()
        norm = torch.nn.utils.clip_grad_norm_(masters, self.clip)
        scale = 1.0
        if self.schedule == "cosine":
            scale = (1 + math.cos(math.pi * min(self.steps, self.total) / self.total)) / 2
        for group, lr in zip(self.optimizer.param_groups, self.base):
            group["lr"] = self.lr_min + (lr - self.lr_min) * scale
        self.optimizer.step()
        with torch.no_grad():
            for flat, master, grad in zip(self.flat, masters, self.grad):
                flat.copy_(master)
                grad.zero_()
                master.grad = None  # leaves its memory to the next forward pass
            self.steps += 1
            for g, average in self.averages.items():
                for mean, master in zip(average, masters):
                    mean.lerp_(master, 1 - (1 - 1 / self.steps) ** (g + 1))
        return norm

    @torch.no_grad()
    def use(self, average=None):
        """Load one of the averages into the model, or the current iterate again."""
        for flat, source in zip(self.flat, self.masters() if average is None else self.averages[average]):
            flat.copy_(source)

    def state(self):
        cpu = lambda tensors: [t.detach().cpu() for t in tensors]
        return {"optimizer": self.optimizer.state_dict(), "steps": self.steps, "masters": cpu(self.masters()),
                "averages": {g: cpu(a) for g, a in self.averages.items()}}

    @torch.no_grad()
    def load(self, state):
        self.optimizer.load_state_dict(state["optimizer"])
        self.steps = state["steps"]
        for master, flat, saved in zip(self.masters(), self.flat, state["masters"]):
            master.copy_(saved)
            flat.copy_(saved)
        for g, average in self.averages.items():
            for mean, saved in zip(average, state["averages"][g]):
                mean.copy_(saved)


def parameter_groups(cfg, student, projector):
    """The same decay split as utils.get_optimizer_params, plus the projector."""
    named = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    groups = [
        ([p for n, p in named if not no_decay(n)], cfg.lr, cfg.weight_decay),
        ([p for n, p in named if no_decay(n)], cfg.lr, 0.0),
        (list(projector.parameters()), cfg.projector_lr, 0.01),
    ]
    return [g for g in groups if g[0]]  # LoRA has no second group


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def select_pairs(cfg, distiller, device, cache_file=None):
    """Teacher layer, student layer and weight.

    * BI: the K layers with the largest Block Influence on 256 training prompts, with softmax weights.
    * BI-uniform: the same layers with equal weights.
    * PPL: the K layers whose states predict the next token worst, as in IMPACT's ablation.
    * first, last, random: K layers with equal weights. `random` depends on the training seed.
    * all: every student layer with the teacher layer of the same relative depth.
    """
    if cfg.layer_pairs:
        chosen = [tuple(map(int, pair.split("-"))) for pair in cfg.layer_pairs.split(",")]
        return [(l, m, 1 / len(chosen)) for l, m in chosen]
    teacher, student = distiller.teacher_model, distiller.student_model
    depth = teacher.config.num_hidden_layers, student.config.num_hidden_layers
    if cfg.select not in ("BI", "BI-uniform"):
        if cfg.select not in ("PPL", "first", "last", "random", "all"):
            raise ValueError(f"unknown layer selection {cfg.select}")
        scores = ppl_scores(cfg, distiller, device) if cfg.select == "PPL" else None
        return build_impact_alignment_pairs(
            "1-1" if cfg.select == "all" else "BI", cfg.select, [torch.zeros(1)] * 2, cfg.layers, *depth,
            bi_tau=cfg.tau, random_seed=cfg.seed, precomputed_layer_scores=scores)[0]
    if cache_file is not None and cache_file.exists():
        scores = torch.tensor(json.loads(cache_file.read_text()))
    else:
        prompts = load_impact_calib_prompts(cfg.data, max_samples=256)
        scores = calibrate_bi_scores_offline(teacher, distiller.teacher_tokenizer, prompts,
                                             max_length=MAX_LENGTH, batch_size=1).float().cpu()
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            part = cache_file.with_suffix(f".{os.getpid()}")  # another process may read or write the same file
            part.write_text(json.dumps(scores.tolist()))
            part.replace(cache_file)
    pairs, _, _ = build_impact_alignment_pairs(
        "BI", "BI", [torch.zeros(1)] * 2, cfg.layers, *depth, bi_tau=cfg.tau, precomputed_layer_scores=scores)
    return [(l, m, 1 / len(pairs)) for l, m, _ in pairs] if cfg.select == "BI-uniform" else pairs


@torch.no_grad()
def ppl_scores(cfg, distiller, device, count=64):
    """Mean next-token loss of every teacher layer on the first training examples."""
    total, tokenizer = 0., distiller.teacher_tokenizer
    for row in read_rows(Path(cfg.data) / "train.jsonl", count):
        ids = tokenizer(row["prompt"] + row["output"], add_special_tokens=False)["input_ids"][:MAX_LENGTH]
        states = forward_padded(distiller.teacher_model, [np.asarray(ids, dtype=np.int64)], device, True).hidden_states
        total = total + compute_ppl_layer_scores(states, distiller.teacher_model, torch.tensor([ids[1:]], device=device))
    return (total / count).float().cpu()


def plain(student):
    """The student without adapters. A LoRA student may go on training, so a copy is merged."""
    return copy.deepcopy(student).merge_and_unload() if hasattr(student, "merge_and_unload") else student


def save_student(student, tokenizer, path, name=""):
    student.config._name_or_path = name or student.config._name_or_path
    tied = student.config.tie_word_embeddings  # the output layer is then stored as the token embedding
    state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items() if not (tied and k == "lm_head.weight")}
    student.save_pretrained(path, state_dict=state)
    tokenizer.save_pretrained(path)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def read_rows(path, limit=0):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    return rows[:limit] if limit else rows


def reuse(shared, slot, key, build):
    """The value that an earlier run in this process built for `key`. Another key frees it first."""
    if slot not in shared or shared[slot][0] != key:
        shared.pop(slot, None)
        free_memory()
        shared[slot] = key, build()
    return shared[slot][1]


def load_distiller(cfg, device, shared):
    """The original Distiller. Its frozen parts are loaded once per process."""
    args = reference_args(cfg)

    class Reusing(Distiller):
        def load_teacher_model(self):
            load = super().load_teacher_model
            model, tokenizer = reuse(shared, "teacher", cfg.teacher, load)
            self.teacher_hidden_size = model.config.hidden_size
            return model, tokenizer

        def projector_init(self):
            def build(start=super().projector_init):
                start()
                return (self.t2s_projector.weight.detach().clone(), self.student_overlap_token_ids,
                        self.part_teacher_head_pinv)
            weight, self.student_overlap_token_ids, self.part_teacher_head_pinv = reuse(
                shared, "projectors", (cfg.student, cfg.teacher), build)
            self.t2s_projector.weight.data.copy_(weight)

    distiller = Reusing(args, device)
    student = distiller.student_model
    fuse_gelu(student)
    if cfg.lora:
        student.to(distiller.dtype)  # as DeepSpeed does, peft starts its weights in FP32
        student.get_base_model().disable_input_require_grads()  # only gradient checkpointing needs it
    distiller.t2s_projector.to(device, distiller.dtype)
    return distiller


def restore_body(distiller):
    """Load the teacher's layers again if an earlier run has dropped them."""
    teacher = distiller.teacher_model
    if getattr(teacher, teacher.base_model_prefix) is None:
        whole, _ = Distiller.load_teacher_model(distiller)
        setattr(teacher, teacher.base_model_prefix, getattr(whole, teacher.base_model_prefix))
        teacher.eval()


def teacher_targets(cfg, distiller, examples, device, bi_cache):
    """Aligned layers, projections and the filled teacher cache."""
    restore_body(distiller)
    student, teacher = distiller.student_model, distiller.teacher_model
    s_tok, t_tok, pairs, projections = distiller.student_tokenizer, distiller.teacher_tokenizer, [], None
    if cfg.method != "base":
        pairs = select_pairs(cfg, distiller, device, bi_cache)
        if cfg.projection == "vocab":
            projections = [compute_vocab_projection(teacher, student, t_tok, s_tok, lambda_reg=cfg.ridge)] * len(pairs)
        elif cfg.projection == "random":  # orthonormal columns, a control for the two fitted maps
            size = teacher.config.hidden_size, student.config.hidden_size
            projections = [torch.linalg.qr(torch.randn(size, generator=torch.Generator().manual_seed(cfg.seed + k)))[0]
                           .to(device) for k in range(len(pairs))]
        else:
            projections = calibrate_projections(cfg.projection, student, teacher, examples, pairs, device,
                                                cfg.calibration)
        log("layers " + ", ".join(f"{l}->{m} ({w:.3f})" for l, m, w in pairs))
    rows = {"base": 0, "ppd": examples.bound[-1], "impact": examples.token[-1]}[cfg.method]
    size = 2 * (examples.align[-1] * teacher.config.hidden_size + rows * len(pairs) * student.config.hidden_size)
    where = cfg.cache
    if where == "auto":
        # Sampled responses are longer than the references.
        needed = size * (1 + 2 * cfg.on_policy) + cfg.reserve_gb * 1e9
        where = "cuda" if device.type == "cuda" and needed < torch.cuda.mem_get_info()[0] else "cpu"
    cache = TeacherCache(examples, teacher, projections, pairs, cfg.method, device, where, torch.bfloat16)
    log(f"teacher cache {cache.gigabytes():.1f} GB on {where}")
    return pairs, projections, cache


class Meter:
    """GPU load, sampled by nvidia-smi and averaged over the phases of a run."""

    def __init__(self):
        self.marks, self.process = [], None
        if shutil.which("nvidia-smi"):
            self.log = tempfile.TemporaryFile("w+")
            own = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            self.process = subprocess.Popen(
                ["nvidia-smi", *(["-i", own] if own else []), "--query-gpu=timestamp,utilization.gpu,power.draw", "--format=csv,noheader,nounits",
                 "-lms", "500"], stdout=self.log, stderr=subprocess.DEVNULL)
            weakref.finalize(self, self.process.terminate)  # also when the run fails

    def mark(self, phase):
        """`phase` starts now."""
        self.marks.append((time.time(), phase))

    def close(self):
        if self.process is None:
            return {}
        self.process.terminate()
        self.process.wait()
        self.log.seek(0)
        phases = {}
        for line in self.log.read().splitlines():
            try:
                stamp, *values = line.split(", ")
                now = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").timestamp()
                phase = next(name for start, name in reversed(self.marks) if start <= now)
                phases.setdefault(phase, []).append([float(v) for v in values])
            except (ValueError, StopIteration):
                continue  # a cut line, or a sample from before the first mark
        self.log.close()
        return {k: dict(zip(("busy", "watts"), np.mean(v, 0).round(1).tolist())) for k, v in phases.items()}


class StepLog:
    """Every scalar of every step as one JSON line. The GPU values are fetched in blocks.

    The run ends with an error when the loss or its gradient is not finite.
    """

    def __init__(self, path, done, block=50):
        lines = path.read_text().splitlines() if path.exists() else []
        kept = [line for line in lines if json.loads(line)["step"] <= done]  # a resumed run repeats some steps
        path.write_text("".join(line + "\n" for line in kept))
        self.path, self.block, self.rows = path, block, []

    def add(self, host, values):
        self.rows.append((host, list(values), [torch.as_tensor(v, dtype=torch.float32).detach() for v in values.values()]))
        if len(self.rows) >= self.block:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        device = next(v.device for _, _, values in self.rows for v in values if v.dim() == 0)
        numbers = iter(torch.stack([v.to(device) for _, _, values in self.rows for v in values]).tolist())
        broken = None
        with self.path.open("a") as f:
            for host, names, _ in self.rows:
                row = {**host, **{n: float(f"{next(numbers):.6g}") for n in names}}
                f.write(json.dumps(row) + "\n")
                if broken is None and not math.isfinite(row["loss"] + row["gnorm"]):
                    broken = row["step"]
        self.rows = []
        if broken is not None:
            raise FloatingPointError(f"the loss or its gradient is not finite at step {broken}, see {self.path.name}")


def run(cfg, bi_cache=None, on_epoch=None, shared=None):
    """Train and evaluate one student.

    Runs in one process can pass the same `shared` dict. A run then takes over what the
    previous one prepared, as far as its settings agree: the frozen teacher, the examples and
    the teacher cache.
    """
    began, alone = time.time(), shared is None
    shared = {} if alone else shared
    root = Path(cfg.data).parent
    evaluator = reuse(shared, "evaluator", root, lambda: Evaluator(root))  # forks its workers before CUDA starts
    meter = Meter()
    meter.mark("setup")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # the CPU is for tests
    gpu = device.type == "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    distiller = load_distiller(cfg, device, shared)
    student, teacher = distiller.student_model, distiller.teacher_model.eval()
    s_tok, t_tok = distiller.student_tokenizer, distiller.teacher_tokenizer
    if cfg.freeze_embeddings:
        for module in embedding_modules(student):
            module.requires_grad_(False)
    log(f"models ready in {time.time() - began:.0f}s")

    rows = read_rows(Path(cfg.data) / "train.jsonl", cfg.train_limit)
    if cfg.extra:
        rows += read_rows(cfg.extra, cfg.train_limit)
    prompts, impact = [r["prompt"] for r in rows], cfg.method == "impact"
    source = cfg.student, cfg.teacher, cfg.data, cfg.extra, cfg.train_limit, cfg.scope, impact
    examples = reuse(shared, "examples", source, lambda: Examples(
        prompts, [r["output"] for r in rows], s_tok, t_tok, impact=impact, scope=cfg.scope))
    log(f"{len(examples)} examples, {examples.align[-1]} aligned tokens, {examples.bound[-1]} shared "
        f"boundaries, {time.time() - began:.0f}s")
    pairs, projections, cache = [], None, None
    if cfg.kd_rate or cfg.method != "base":  # otherwise the labels are the only target
        choice = () if cfg.method == "base" else (
            cfg.layers, cfg.select, cfg.layer_pairs, cfg.tau, cfg.ridge, cfg.projection, cfg.calibration,
            cfg.seed if "random" in (cfg.select, cfg.projection) else None)
        pairs, projections, cache = reuse(shared, "cache", (source, cfg.method, cfg.cache, *choice),
                                          lambda: teacher_targets(cfg, distiller, examples, device, bi_cache))
        log(f"teacher targets ready, {time.time() - began:.0f}s")
    objective = Objective(cfg, distiller, examples, pairs, device)
    rollouts = None
    if cfg.on_policy:
        restore_body(distiller)
        rollouts = Rollouts(cfg, distiller, projections, pairs, device)
    distiller.teacher_model = None
    if rollouts is None:
        setattr(teacher, teacher.base_model_prefix, None)  # the loss only needs its output layer
    free_memory()

    batches = math.ceil(len(examples) / cfg.batch)
    per_epoch = batches // cfg.accumulation
    total = per_epoch * cfg.epochs
    if cfg.max_steps:
        total = min(total, cfg.max_steps)
    exponents = [float(g) for g in str(cfg.average).split(",") if g]
    engine = FlatAdamW(parameter_groups(cfg, student, distiller.t2s_projector), total, cfg.clip,
                       schedule=cfg.schedule, averages=exponents)
    limit = cfg.dev_limit or None
    dev_sets = {k: (p, limit, n) for k, (p, _, n) in DEV_SETS.items()}
    # The last epoch needs no selection when it is the only candidate. The final evaluation scores it.
    dev_start = min(cfg.dev_start, cfg.epochs)
    single = cfg.final_dev_seeds > 0 and not exponents and dev_start == cfg.epochs
    checkpoint = (out if cfg.keep else Path(tempfile.mkdtemp())) / "best"
    history, best, first_epoch = [], {"score": -1.0}, 0
    state_file = out / "state.pt"
    if state_file.exists():
        saved = torch.load(state_file, map_location="cpu", weights_only=False)
        engine.load(saved["engine"])
        history, best, first_epoch = saved["history"], saved["best"], saved["epoch"]
        objective.rng.setstate(saved["stride_rng"])
        torch.set_rng_state(saved["rng"])
        if gpu:
            torch.cuda.set_rng_state(saved["cuda_rng"])
        log(f"resumed after epoch {first_epoch}")
    ready = time.time()
    meter.mark("train")
    log(f"{total} steps, {per_epoch} per epoch")
    data_seed = cfg.seed if cfg.data_seed < 0 else cfg.data_seed
    train_seconds = 0.0
    steplog = StepLog(out / "steps.jsonl", engine.steps) if cfg.log_steps else None
    for epoch in range(first_epoch, cfg.epochs):
        started, sums, counts, steps = time.time(), {}, {}, 0
        order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(data_seed + epoch)).tolist()
        sampled = {}  # microbatch: rows of its sampled responses, which replace the references for KD
        if rollouts is not None and epoch >= cfg.on_policy_after:
            pick, queries = random.Random(f"{cfg.seed}-{epoch}"), []
            for j in range(per_epoch * cfg.accumulation):
                if pick.random() < cfg.on_policy:
                    own = [prompts[i] for i in order[j * cfg.batch:(j + 1) * cfg.batch]]
                    sampled[j] = range(len(queries), len(queries) + len(own))
                    queries += own
            rollouts.refresh(epoch, queries)
            log(f"epoch {epoch + 1}: {len(queries)} sampled responses, {time.time() - started:.0f}s")
        student.train()

        def averages():
            return {n: float(v) / counts[n] for n, v in sums.items()}

        def record_values(values):
            for n, v in values.items():
                sums[n], counts[n] = sums.get(n, 0) + v, counts.get(n, 0) + 1

        for k in range(per_epoch):
            if engine.steps >= total:
                break
            micro = {j: order[j * cfg.batch:(j + 1) * cfg.batch]
                     for j in range(k * cfg.accumulation, (k + 1) * cfg.accumulation)}
            labels = sum(len(examples.rows[i]["s"]) - examples.rows[i]["ps"] for m in micro.values() for i in m)
            terms = {}  # what this step logs, averaged over its microbatches
            for j, indices in micro.items():
                stride = objective.rng.choice((1, 2)) if cfg.mode == "multiscale" else 1
                if j in sampled:
                    if cfg.kd_rate < 1:  # cross-entropy on the reference, the other terms on the samples
                        base, _, info = objective(objective.collate(indices, None), labels / cfg.accumulation,
                                                  distill=False)
                        (base / cfg.accumulation).backward()
                        record_values(info)
                    batch = objective.collate(sampled[j], rollouts.cache, stride, rollouts.examples)
                else:
                    batch = objective.collate(indices, cache, stride)
                base, aux, info = objective(batch, labels / cfg.accumulation, reference=j not in sampled,
                                            distill=cache is not None)
                if cfg.diagnose and engine.steps % cfg.diagnose == 0 and cfg.method != "base":
                    diagnose(engine, base, aux)
                ((base + cfg.weight * aux) / cfg.accumulation).backward()
                info = {f"op_{n}": v for n, v in info.items()} if j in sampled else info
                record_values(info)
                for n, v in {"loss": (base + cfg.weight * aux).detach(), **info}.items():
                    terms[n] = terms.get(n, 0) + v / len(micro)
            norm = engine.step()
            record_values({"gnorm": norm})
            steps += 1
            if steplog is not None:
                steplog.add({"step": engine.steps, "epoch": epoch + 1, "lr": engine.optimizer.param_groups[0]["lr"],
                             "tokens": labels}, {**terms, "gnorm": norm})
            if engine.steps % cfg.log_every == 0:
                done = time.time() - started
                log(f"epoch {epoch + 1} step {engine.steps}/{total} {1000 * done / steps:.0f} ms/step " +
                    " ".join(f"{n} {v:.4f}" for n, v in averages().items()))
        if steplog is not None:
            steplog.flush()
        if gpu:
            torch.cuda.synchronize()
        if rollouts is not None:
            rollouts.clear()
        seconds = time.time() - started
        train_seconds += seconds
        record = {"epoch": epoch + 1, "step": engine.steps, "train_seconds": round(seconds, 1), **averages()}
        if single:
            best = {"score": -1.0, "epoch": epoch + 1, "average": None}
        elif epoch + 1 >= dev_start and ((epoch + 1) % cfg.dev_every == 0 or epoch + 1 == cfg.epochs):
            started, record["dev"] = time.time(), {"avg": -1.0}
            meter.mark("eval")
            for average in [None, *exponents]:
                engine.use(average)
                candidate = plain(student)
                dev = evaluator.run(candidate, s_tok, dev_sets, (cfg.seed,), cfg.eval_batch)
                record.setdefault("averages", {})[str(average)] = dev["avg"]
                log(f"epoch {epoch + 1} train {seconds:.0f}s average {average} | " + format_result(dev))
                if dev["avg"] > record["dev"]["avg"]:
                    record["dev"] = dev
                if dev["avg"] > best["score"]:
                    best = {"score": dev["avg"], "epoch": epoch + 1, "average": average}
                    save_student(candidate, s_tok, checkpoint, cfg.student_name)
                del candidate
            engine.use()
            record["dev_seconds"] = round(time.time() - started, 1)
            meter.mark("train")
        history.append(record)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if on_epoch is not None:
            on_epoch(record)
        if cfg.save_every and (epoch + 1) % cfg.save_every == 0 and epoch + 1 < cfg.epochs:
            torch.save({"engine": engine.state(), "history": history, "best": best, "epoch": epoch + 1,
                        "stride_rng": objective.rng.getstate(), "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state() if gpu else None}, state_file)
        if engine.steps >= total:
            break
    peak = torch.cuda.max_memory_allocated() / 1e9 if gpu else 0.
    result = {"config": asdict(cfg), "best": best, "history": history, "peak_gb": round(peak, 2),
              "setup_seconds": round(ready - began), "train_seconds": round(train_seconds),
              "gpu": torch.cuda.get_device_name() if gpu else "cpu"}
    if best["score"] >= 0 and (cfg.final_dev_seeds or cfg.test) or single:
        meter.mark("eval")
        student.zero_grad()
        model = plain(student) if single else None
        del engine, objective, rollouts, distiller, student, teacher
        free_memory()
        if single and cfg.keep:
            save_student(model, s_tok, checkpoint, cfg.student_name)
        final_evaluation(cfg, result, evaluator, s_tok, out, dev_sets, model or checkpoint)
        if single:
            best["score"] = result["dev"]["avg"]
    if alone:
        evaluator.close()
    result["load"] = meter.close()
    result["seconds"] = round(time.time() - began)
    part = out / "result.part"
    part.write_text(json.dumps(result, indent=1))
    part.replace(out / "result.json")  # appears complete, since others wait for this file
    state_file.unlink(missing_ok=True)
    log(f"done in {result['seconds']}s, peak {peak:.1f} GB")
    return result


def diagnose(engine, base, aux):
    """Gradient norms of the two terms and their cosine, before the weight."""
    accumulated, grads = [g.clone() for g in engine.grad], []
    for value in (base, aux):
        for g in engine.grad:
            g.zero_()
        value.backward(retain_graph=True)
        grads.append(torch.cat([g.float() for g in engine.grad[:-1]]))  # without the projector
    for g, before in zip(engine.grad, accumulated):
        g.copy_(before)
    a, b = grads
    log(f"gradient norms base {a.norm():.4f} alignment {b.norm():.4f} cosine {F.cosine_similarity(a, b, dim=0):.4f}")


def final_evaluation(cfg, result, evaluator, tokenizer, out, dev_sets, student):
    """`student` is a model or the folder of a checkpoint."""
    if isinstance(student, Path):
        from transformers import AutoModelForCausalLM
        student = AutoModelForCausalLM.from_pretrained(student, torch_dtype=torch.bfloat16).eval()
        student.to("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.final_dev_seeds:
        result["dev"] = evaluator.run(student, tokenizer, dev_sets, SEEDS[:cfg.final_dev_seeds], cfg.eval_batch)
        log("dev  " + format_result(result["dev"]))
    if cfg.test:
        result["test"] = evaluator.run(student, tokenizer, TEST_SETS, SEEDS, cfg.eval_batch, dump=out / "responses")
        log("test " + format_result(result["test"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for f in fields(Config):
        if f.type in (bool, "bool"):
            parser.add_argument(f"--{f.name}", action=argparse.BooleanOptionalAction, default=f.default)
        else:
            parser.add_argument(f"--{f.name}", type=type(f.default), default=f.default)
    run(Config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
