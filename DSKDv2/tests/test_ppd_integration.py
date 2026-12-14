"""Offline CPU integration. Only the single-rank distributed calls are stubbed."""
import argparse
from copy import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
from tokenizers import Tokenizer, decoders, models, trainers, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "DSKDv2/code"), str(ROOT / "scripts")]
import arguments
from criterions import build_criterion
from data_utils.distill_datasets import DistillDataset
from distiller import Distiller
import train_ppd


def training_parser():
    parser = argparse.ArgumentParser()
    for group in (arguments.add_model_args, arguments.add_runtime_args, arguments.add_data_args,
                  arguments.add_hp_args, arguments.add_gen_args, arguments.add_peft_args,
                  Distiller.add_distiller_args):
        group(parser)
    # These two switches normally come from deepspeed.add_config_arguments.
    parser.add_argument("--deepspeed", action="store_true")
    parser.add_argument("--deepspeed_config")
    return parser


def make_model(path, texts, width, size, layers):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=size, special_tokens=["<eos>"], show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    ))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", pad_token="<eos>",
                                  model_input_names=["input_ids", "attention_mask"])
    fast.save_pretrained(path)
    config = GPT2Config(vocab_size=len(fast), n_layer=layers, n_head=4, n_embd=width,
                        n_positions=96, eos_token_id=0, bos_token_id=0)
    GPT2LMHeadModel(config).save_pretrained(path)


class TrainingTests(unittest.TestCase):
    def test_launcher_options(self):
        parser = training_parser()
        for pair, config in train_ppd.PAIRS.items():
            for mode in ("base", "impact", "single", "separate", "paired", "multiscale"):
                cli = train_ppd.parse_args([pair, "--mode", mode])
                save, cmd = train_ppd.command(cli, cli.weights[0], 10)
                args = parser.parse_args(cmd[cmd.index("--base-path"):])
                self.assertEqual(str(save), args.save_dir)
                self.assertTrue(args.skip_test_during_training)
                self.assertEqual(args.peft == "lora", config.lora)
                self.assertTrue(args.init_s2t_projector)
                self.assertEqual(args.impact_top_k, 4 if mode == "base" else config.layers)
                self.assertTrue(Path(args.deepspeed_config).exists())
                build_criterion(args)

    def test_matched_sweeps(self):
        self.assertEqual(train_ppd.parse_args(["gpt2_340m"]).weights, [.05])
        self.assertEqual(train_ppd.parse_args(["gpt2_340m", "--base", "ce"]).weights, [.2])
        self.assertEqual(train_ppd.parse_args(["gpt2_340m", "--mode", "impact"]).weights, [2.])
        configs = [train_ppd.parse_args(["gpt2_340m", "--mode", mode, "--sweep", "--seed", "10", "20"])
                   for mode in ("impact", "paired")]
        self.assertEqual(configs[0].weights, configs[1].weights)
        paths = [train_ppd.command(config, w, s)[0]
                 for config in configs for w in config.weights for s in config.seed]
        self.assertEqual(len(paths), len(set(paths)))
        self.assertIn(2., configs[0].weights)
        self.assertIn(.2, configs[1].weights)

    @patch.object(dist, "get_rank", return_value=0)
    @patch.object(dist, "get_world_size", return_value=1)
    @patch.object(dist, "all_reduce", return_value=None)
    def test_training(self, *_):
        torch.manual_seed(1)
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (ROOT / "data/dolly/train.jsonl").open(encoding="utf-8") as f:
                data = [json.loads(next(f)) for _ in range(150)]
            rows = data[:3] + [{"prompt": "abcd", "output": "This đây is a short answer!"}]
            for split in ["train", "dev"]:
                (root / f"{split}.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
            texts = [x["output"] for x in data]
            make_model(root / "s", texts, 24, 308, 2)
            make_model(root / "t", texts, 32, 400, 3)
            for base, mode in [("ce", "paired"), ("eta", "paired"), ("eta", "multiscale"),
                               ("eta", "impact"), ("eta", "base"), ("ce", "base")]:
                with self.subTest(base=base, mode=mode):
                    cli = train_ppd.parse_args(["gpt2_340m", "--base", base, "--mode", mode])
                    _, cmd = train_ppd.command(cli, cli.weights[0], 10)
                    args = training_parser().parse_args(cmd[cmd.index("--base-path"):])
                    args.model_path, args.teacher_model_path = str(root / "s"), str(root / "t")
                    args.teacher_model_type, args.data_dir = "gpt2", tmp
                    args.model_dtype, args.max_length, args.max_prompt_length = "fp32", 64, 22
                    args.impact_bi_calib_samples, args.impact_top_k = 2, 2
                    self.check_updates(args, len(rows))

    def check_updates(self, args, count):
        model = Distiller(args, torch.device("cpu"))
        tokenizers = (model.student_tokenizer, model.teacher_tokenizer)
        ds = DistillDataset(args, "train", *tokenizers)
        dev = DistillDataset(args, "dev", *tokenizers)
        self.assertNotIn("ppd_indices", dev.collate([dev[0]]))
        batch = ds.collate([ds[i] for i in range(count)])
        ds.move_to_device(batch, torch.device("cpu"))
        labels = batch["label_batch"]
        labels["loss_denom"] = labels["loss_mask"].sum()
        criterion = build_criterion(args)
        if "ppd" in args.criterion:
            self.check_zero_weight(args, model, batch)
        opt = torch.optim.AdamW(model.student_model.parameters(), lr=.001)
        model.add_optimizer_param_group(opt)
        for _ in range(2):
            opt.zero_grad()
            loss, log = model(criterion, batch, {})
            loss.backward()
            grad = model.student_model.get_input_embeddings().weight.grad
            self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0 and torch.isfinite(loss))
            self.assertTrue(all(p.grad is None for p in model.teacher_model.parameters()))
            if "ppd" in args.criterion:
                self.assertGreater(log["ppd_coverage"][0], 0)
                self.assertGreater(log["ppd_loss"][0], 0)
                self.assertTrue(criterion.ppd._bi_calib_done)
                self.assertFalse(criterion.ppd._W_proj.requires_grad)
                self.assertEqual(sum(p.numel() for p in criterion.ppd.parameters()), 0)
            else:
                self.assertNotIn("ppd_indices", batch)
            opt.step()

    def check_zero_weight(self, args, model, batch):
        # With dropout disabled, turning off alignment must reproduce the base.
        model.eval()
        zero = copy(args)
        zero.ppd_lambda = 0.
        base = copy(args)
        base.criterion = "cross_entropy" if args.criterion == "ppd" else "dual_space_kd_v2_with_eta"
        inputs = {k: v for k, v in batch.items() if k != "ppd_indices"}
        with torch.no_grad():
            reference, _ = model(build_criterion(base), inputs, {})
            value, log = model(build_criterion(zero), inputs, {})
        torch.testing.assert_close(value, reference)
        self.assertEqual(log["ppd_loss"], [0.])
        model.train()


if __name__ == "__main__":
    unittest.main()
