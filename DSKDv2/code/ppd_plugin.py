"""PPD in the place of IMPACT inside the criterion of another baseline.

Every `*_IMPACT` criterion adds `impact_lambda * module.compute_loss(...)` to the loss of its
baseline. With `--alignment ppd` that module is PPDModule: shared response boundaries, two
consecutive increments under one cosine, and one orthogonal map per layer that is fitted on
the increments of the initial student.
"""
import json
from itertools import islice
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from impact_utils import IMPACTModule, SplitText, build_impact_alignment_pairs, resolve_teacher_tokenizer
from ppd import PairedPrefixAlignment, prefix_layout, prefix_terms, response_boundaries, shared_indices


def build_alignment(args):
    """The alignment loss that a `*_IMPACT` criterion adds to its baseline.

    It is a mean over the batch. DSKDv2 adds it to other means. The criteria of the other baselines add it to sums over
    tokens and divide everything by `batch_denom`, the number of response tokens, so it keeps 1 / batch_denom of its
    weight. The published scripts train like this. With `--alignment-per-batch` (`per_batch`) those criteria multiply it
    by batch_denom first. ALM needs no correction, as it gives the gradients of all its terms the same norm.
    """
    module = {"impact": IMPACTModule, "ppd": PPDModule}[getattr(args, "alignment", "impact")](args)
    module.per_batch = getattr(args, "alignment_per_batch", False)
    return module


class PPDModule(PairedPrefixAlignment):
    def __init__(self, args):
        if not hasattr(args, "ppd_mode"):
            args.ppd_mode = "paired"
        super().__init__(args)
        if self.mode != "paired":
            raise ValueError("the plug-in supports the paired loss only")
        self.max_prompt, self.samples = args.max_prompt_length, args.ppd_calibration
        self.pairs, self.maps, self.known = None, None, {}

    def prepare(self, distiller):
        """Choose the layers and fit the maps once, before the first update of the student."""
        if self.maps is not None:
            return
        self._ensure_bi_calibrated(distiller, None)
        if self._frozen_layer_scores is None:
            raise ValueError("PPD needs offline Block Influence scores. Keep --impact-bi-calib-offline.")
        depth = [m.config.num_hidden_layers for m in (distiller.teacher_model, distiller.student_model)]
        self.pairs = build_impact_alignment_pairs(
            "BI", "BI", [torch.zeros(1)] * 2, self.top_k, *depth, bi_tau=self.bi_tau,
            precomputed_layer_scores=self._frozen_layer_scores.float().cpu())[0]
        self.maps = self.fit(distiller)
        print("[PPD] teacher layer -> student layer (weight): "
              + ", ".join(f"{l}->{m} ({w:.3f})" for l, m, w in self.pairs), flush=True)

    def boundaries(self, student_tok, teacher_tok, text):
        """Positions of the shared response boundaries in both inputs, as in the collator of the data."""
        if text not in self.known:
            ends = []
            for tok in (student_tok, teacher_tok):
                prompt = len(tok(text.prompt, add_special_tokens=False)["input_ids"][:self.max_prompt])
                offsets = tok(text.response, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                ends.append(response_boundaries(offsets, prompt, self.max_length))
            self.known[text] = shared_indices(*ends)
        return self.known[text]

    def encode(self, tok, text):
        prompt, response = (tok(part, add_special_tokens=False)["input_ids"] for part in (text.prompt, text.response))
        ids = (prompt[:self.max_prompt] + response + [tok.eos_token_id])[:self.max_length]
        return torch.tensor(ids[:-1], dtype=torch.long)  # the last id is only a label

    @torch.no_grad()
    def fit(self, distiller, batch=16):
        """Per layer the semi-orthogonal W that maximizes <T W, S> over the increments T and S."""
        student, teacher = distiller.student_model, distiller.teacher_model
        toks = distiller.student_tokenizer, resolve_teacher_tokenizer(distiller)
        device, training, cross = next(teacher.parameters()).device, student.training, [0.] * len(self.pairs)
        with open(Path(distiller.args.data_dir) / "train.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in islice(f, self.samples)]
        texts = [SplitText(r["prompt"], r["output"]) for r in rows]
        student.eval()
        for part in (texts[a:a + batch] for a in range(0, len(texts), batch)):
            states = []
            for model, tok in zip((student, teacher), toks):
                ids = [self.encode(tok, text) for text in part]
                mask = pad_sequence([torch.ones_like(x) for x in ids], batch_first=True).to(device)
                states.append(model(input_ids=pad_sequence(ids, batch_first=True).to(device), attention_mask=mask,
                                    output_hidden_states=True, use_cache=False).hidden_states)
            for b, text in enumerate(part):
                at = self.boundaries(*toks, text).to(device)
                for k, (l, m, _) in enumerate(self.pairs if len(at) > 1 else ()):
                    ds, dt = states[0][m][b, at[:, 0]].float().diff(dim=0), states[1][l][b, at[:, 1]].float().diff(dim=0)
                    cross[k] = cross[k] + dt.T @ ds
        student.train(training)
        maps = []
        for c in cross:
            u, _, vh = torch.linalg.svd(c, full_matrices=False)
            maps.append(u @ vh)
        return maps

    def compute_loss(self, distiller, student_hidden_states, teacher_hidden_states, student_offsets_batch,
                     teacher_offsets_batch, student_mask, teacher_mask, teacher_labels=None):
        """The signature of IMPACTModule.compute_loss. The offsets carry the tokenizer and the text."""
        self.prepare(distiller)
        device = student_hidden_states[0].device
        rows = [self.boundaries(s.source[0], t.source[0], s.source[1]) if len(s) else torch.zeros(0, 2, dtype=torch.long)
                for s, t in zip(student_offsets_batch, teacher_offsets_batch)]
        if max(map(len, rows)) < 3:  # no window. The zero keeps the graph that some trainers need
            return 0. * student_hidden_states[self.pairs[0][1]].float().sum()
        index = pad_sequence(rows, batch_first=True, padding_value=-1).to(device)
        previous, usable = prefix_layout(index[:, :, 0] >= 0, "paired", 1)
        at, (s_at, t_at) = torch.arange(len(rows), device=device)[:, None], index.clamp_min(0).unbind(-1)
        loss = 0.
        for (l, m, weight), W in zip(self.pairs, self.maps):
            with torch.no_grad():
                target = teacher_hidden_states[l][at, t_at].float() @ W
            sums, counts = prefix_terms(student_hidden_states[m][at, s_at], target, previous, usable)
            loss = loss + weight * (sums / counts.clamp_min(1)).mean()
        return loss
