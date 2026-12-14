"""Paired Prefix Distillation (PPD) on shared response boundaries."""

import math
import random

import torch

from impact_utils import IMPACTModule, build_impact_alignment_pairs


PPD_CRITERIA = ("ppd", "dual_space_kd_v2_ppd")


def response_boundaries(offsets, prompt_len, max_length):
    """Map response character ends to positions in the shifted model input.

    Both tokenizers see the same raw response. A Unicode character can occupy
    several BPE tokens. Only its last piece represents a complete prefix.
    """
    ends = {}
    if 0 < prompt_len < max_length:
        ends[0] = prompt_len - 1
    for i, (start, end) in enumerate(offsets):
        position = prompt_len + i
        # The collator truncates *before* dropping the last ID for LM labels.
        if position >= max_length - 1:
            break
        if end <= start:
            continue
        if i + 1 < len(offsets) and offsets[i + 1][0] < end:
            continue
        ends[end] = position
    return ends


def shared_indices(student_ends, teacher_ends):
    """Keep the ordered intersection, without re-tokenizing prompt + response."""
    pairs = [(pos, teacher_ends[end]) for end, pos in student_ends.items()
             if end in teacher_ends]
    return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2)


def prefix_layout(valid, mode, stride):
    """Compute per-example predecessor indices and usable ends once per batch."""
    columns = torch.arange(valid.size(1), device=valid.device)
    lengths = valid.sum(1, keepdim=True)
    # Short examples still train on adjacent pairs at multiscale steps.
    step = torch.where(lengths >= 2 * stride + 1, stride, 1)
    previous = (columns - step).clamp_min(0)
    first = step if mode == "single" else 2 * step
    return previous, valid & (columns >= first)


def prefix_terms(student, teacher, previous, usable, mode="paired", eps=1e-6):
    """Per-sample sums and counts. Input rows are right-padded shared prefixes."""
    def increments(states):
        states = states.float()
        before = previous.unsqueeze(-1).expand_as(states)
        return states - states.gather(1, before)

    ds, dt = increments(student), increments(teacher)

    def pool(values):
        # Equivalent to concatenating consecutive increments before cosine.
        if mode in ("paired", "multiscale"):
            return values + values.gather(1, previous)
        return values

    dot = pool((ds * dt).sum(-1))
    energy_s = pool(ds.square().sum(-1))
    energy_t = pool(dt.square().sum(-1))
    denom = energy_s.clamp_min(eps**2).sqrt() * energy_t.clamp_min(eps**2).sqrt()
    distance = 1 - (dot / denom).clamp(-1, 1)
    if mode == "separate":
        # Match PPD's sliding windows, but normalize each half independently.
        distance = 0.5 * (distance + distance.gather(1, previous))
        energy_t = energy_t + energy_t.gather(1, previous)
    keep = usable & (energy_t > eps**2)
    return distance.masked_fill(~keep, 0).sum(1), keep.sum(1)


class PairedPrefixAlignment(IMPACTModule):
    """Reuse the fixed vocabulary projection and BI calibration across steps."""

    def __init__(self, args):
        super().__init__(args)
        self.mode = args.ppd_mode
        self.boundary_mode = "shared-response"
        self.rng = random.Random(args.seed + 1000)
        self._pairs = None
        if self.choose_align != "BI":
            raise ValueError("PPD requires BI depth mapping")
        if not all(math.isfinite(v) and v > 0 for v in (
            self.top_k, self.bi_tau, self.lambda_reg, self.bi_calib_samples, self.bi_calib_batch_size
        )):
            raise ValueError("PPD requires positive finite layer, calibration and ridge settings")

    def _ensure_initialized(self, distiller):
        if not self._initialized:
            super()._ensure_initialized(distiller)
            if self._W_proj is None or not torch.isfinite(self._W_proj).all() or not self._W_proj.any():
                raise ValueError("PPD requires a finite, nonzero projection. Check vocabulary overlap.")

    def _layers(self, distiller, student, teacher, labels):
        if self._pairs is not None:
            return self._pairs
        self._ensure_bi_calibrated(distiller, teacher, labels)
        pairs, _, _ = build_impact_alignment_pairs(
            self.choose_align, self.choose_layer, teacher, self.top_k,
            len(teacher) - 1, len(student) - 1, bi_tau=self.bi_tau,
            teacher_model=distiller.teacher_model, teacher_labels=labels,
            random_seed=self.random_seed, precomputed_layer_scores=self._frozen_layer_scores,
        )
        if self._bi_calib_done and not self.bi_online:
            self._pairs = pairs
        return pairs

    def forward(self, distiller, student, teacher, indices, labels):
        pairs = self._layers(distiller, student, teacher, labels)
        stride = self.rng.choice((1, 2)) if self.mode == "multiscale" else 1
        previous, usable = prefix_layout(indices[:, :, 0] >= 0, self.mode, stride)
        rows = torch.arange(indices.size(0), device=indices.device)[:, None]
        s_idx, t_idx = indices.clamp_min(0).unbind(-1)
        loss = student[0].new_zeros((), dtype=torch.float32)
        coverage = kept = loss
        for t_layer, s_layer, weight in pairs:
            # Project only boundary states. W and teacher states are frozen.
            with torch.no_grad():
                target = teacher[t_layer][rows, t_idx].float() @ self._W_proj
            sums, counts = prefix_terms(
                student[s_layer][rows, s_idx], target, previous, usable,
                mode=self.mode,
            )
            loss = loss + weight * (sums / counts.clamp_min(1)).mean()
            coverage = coverage + weight * (counts > 0).float().mean()
            kept = kept + weight * counts.sum()
        return loss, coverage, kept / usable.sum().clamp_min(1)
