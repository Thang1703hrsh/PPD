"""Paired Prefix Distillation with either the DSKDv2 (ETA) or CE objective."""

import math

import torch
import torch.distributed as dist

from ppd import PairedPrefixAlignment
from .dual_space_kd_v2_with_exact_token_alignment import DualSpaceKDV2WithETA


class PairedPrefixDistillation(DualSpaceKDV2WithETA):
    def __init__(self, args, padding_id=-100):
        super().__init__(args, padding_id)
        if args.on_policy:
            raise ValueError("PPD needs the tokenized reference responses. Disable --on-policy.")
        if not math.isfinite(args.ppd_lambda) or args.ppd_lambda < 0:
            raise ValueError("--ppd-lambda must be finite and nonnegative")
        self.use_eta = args.criterion == "dual_space_kd_v2_ppd"
        self.weight = args.ppd_lambda
        self.ppd = PairedPrefixAlignment(args)

    def forward(self, distiller, batch, logging_output):
        distiller.teacher_model.eval()
        if self.weight:
            self.ppd.prepare(distiller)
        student = distiller.student_model(
            **batch["input_batch"], output_hidden_states=True, use_cache=False
        )
        if self.use_eta or self.weight:
            # CE + PPD only needs the teacher backbone, not its vocabulary logits.
            model = distiller.teacher_model
            if not self.use_eta:
                model = model.base_model
            with torch.no_grad():
                teacher = model(
                    **batch["teacher_input_batch"], output_hidden_states=True, use_cache=False
                )

        labels = batch["label_batch"]
        ce = self.compute_cross_entropy_loss(student.logits, labels["label"], reduction="sum")[0]
        ce = ce / labels["loss_denom"]
        log = {"nll_loss": ce}
        if self.use_eta:
            kd, log = self.compute_dual_space_kd_loss_with_eta(student, teacher, batch, distiller, log)
            base = (1 - self.kd_rate) * ce + self.kd_rate * kd
        else:
            base = ce
            log["kd_loss"] = ce.new_zeros(())

        alignment = coverage = kept = ce.new_zeros(())
        if self.weight:
            alignment, coverage, kept = self.ppd(
                distiller, student.hidden_states, teacher.hidden_states,
                batch["ppd_indices"], batch["teacher_label_batch"]["label"],
            )
        loss = base + self.weight * alignment
        log.update(
            loss=loss, ppd_loss=alignment, ppd_coverage=coverage, ppd_kept=kept,
            accuracy=self.compute_token_accuracy(student.logits, labels),
        )
        # One collective and one host transfer for all scalar training metrics.
        metrics = torch.stack([value.detach().float() for value in log.values()])
        if dist.is_initialized():
            dist.all_reduce(metrics, dist.ReduceOp.SUM)
            metrics.div_(dist.get_world_size())
        for name, value in zip(log, metrics.tolist()):
            logging_output.setdefault(name, []).append(value)
        return loss, logging_output
