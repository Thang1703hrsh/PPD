"""Check the trainer against the original DSKDv2 code. CPU, offline, about a minute.

    python -m unittest tests.test_equivalence
"""
import itertools
import json
import random
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "trainer"), str(ROOT / "DSKDv2/code"), str(ROOT / "tests")]

import alignment_report
import fast_distill as fast
import fast_eval
from criterions import build_criterion
from data_utils.distill_datasets import DistillDataset
from distiller import Distiller
from impact_utils import compute_vocab_projection
from tiny import make_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig, Qwen2Config,
                          Qwen2ForCausalLM)

CPU = torch.device("cpu")
LENGTH, PROMPT = 64, 22


def sample_rows():
    with (ROOT / "data/dolly/train.jsonl").open(encoding="utf-8") as f:
        data = [json.loads(next(f)) for _ in range(150)]
    extra = [{"prompt": "abcd", "output": "This đây is a short answer!"},
             {"prompt": "One word", "output": "Yes"},
             {"prompt": "Emoji", "output": "Nice 😀 work, naïve café."}]
    return data, data[:4] + extra


def reference_step(args, rows, root, model):
    """Loss and gradients of the user's criterion on one padded batch."""
    (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    ds = DistillDataset(args, "train", model.student_tokenizer, model.teacher_tokenizer)
    batch = ds.collate([ds[i] for i in range(len(rows))])
    batch["label_batch"]["loss_denom"] = batch["label_batch"]["loss_mask"].sum()
    criterion = build_criterion(args)
    loss, log = model(criterion, batch, {})
    return loss, log, criterion


def gradients(model, loss):
    params = [p for p in model.student_model.parameters() if p.requires_grad] + [model.t2s_projector.weight]
    return torch.autograd.grad(loss, params)


@patch.object(dist, "get_rank", return_value=0)
@patch.object(dist, "get_world_size", return_value=1)
@patch.object(dist, "all_reduce", return_value=None)
@patch.object(fast, "MAX_LENGTH", LENGTH)
@patch.object(fast, "MAX_PROMPT", PROMPT)
class ObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        data, cls.rows = sample_rows()
        texts = [r["output"] for r in data]
        make_model(cls.root / "s", texts, 24, 308, 2)
        make_model(cls.root / "t", texts, 32, 400, 3)
        # GPT-2 resolves unknown strings to its EOS. Reproduce that behaviour.
        path = cls.root / "s/special_tokens_map.json"
        special = json.loads(path.read_text())
        tok = AutoTokenizer.from_pretrained(cls.root / "s", unk_token="<eos>")
        tok.save_pretrained(cls.root / "s")
        assert "unk_token" not in special and tok.unk_token_id == tok.eos_token_id

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    student_type, teacher_type = "gpt2", "gpt2"

    def compare(self, plugin=False, **options):
        cfg = fast.Config(student_type=self.student_type, teacher_type=self.teacher_type,
                          student=str(self.root / "s"), teacher=str(self.root / "t"),
                          data=str(self.root), weight=.7, layers=2, ridge=2., **options)
        args = fast.reference_args(cfg, "dual_space_kd_v2_impact" if plugin else None, dtype="fp32")
        args.max_length, args.max_prompt_length, args.impact_bi_calib_samples = LENGTH, PROMPT, 3
        if plugin:
            args.alignment, args.ppd_calibration = "ppd", cfg.calibration
        model = Distiller(args, CPU).eval()
        for name, p in model.student_model.named_parameters():
            if "lora_B" in name:  # starts at zero, which would hide the gradient of A
                torch.nn.init.normal_(p, std=.1)
        loss, log, criterion = reference_step(args, self.rows, self.root, model)
        expected = gradients(model, loss)

        examples = fast.Examples([r["prompt"] for r in self.rows], [r["output"] for r in self.rows],
                                 model.student_tokenizer, model.teacher_tokenizer,
                                 impact=cfg.method == "impact")
        pairs, projections = [], []
        if cfg.method != "base":
            module = criterion.impact if plugin or cfg.method == "impact" else criterion.ppd
            with patch.object(fast, "load_impact_calib_prompts",
                              lambda path, max_samples: [r["prompt"] for r in self.rows[:3]]):
                pairs = fast.select_pairs(cfg, model, CPU)
            if plugin:
                projections = fast.calibrate_projections("procrustes", model.student_model, model.teacher_model, examples,
                                                         pairs, CPU, cfg.calibration)
                for a, b in zip(projections, module.maps):
                    torch.testing.assert_close(a, b, rtol=1e-3, atol=1e-4)
            else:
                projections = [compute_vocab_projection(model.teacher_model, model.student_model, model.teacher_tokenizer,
                                                        model.student_tokenizer, lambda_reg=cfg.ridge)] * len(pairs)
                torch.testing.assert_close(projections[0], module._W_proj)
        cache = fast.TeacherCache(examples, model.teacher_model, projections, pairs, cfg.method, CPU,
                                  "cpu", torch.float32, budget=150)
        objective = fast.Objective(cfg, model, examples, pairs, CPU, chunk=50)
        stride = objective.rng.choice((1, 2)) if cfg.mode == "multiscale" else 1
        batch = objective.collate(range(len(self.rows)), cache, stride)
        tokens = sum(len(r["s"]) - r["ps"] for r in examples.rows)
        base, aux, info = objective(batch, tokens)
        value = base + cfg.weight * aux
        torch.testing.assert_close(value, loss, rtol=1e-5, atol=1e-5)
        for name, key in (("ce", "nll_loss"), ("t2s", "t2s_kd_loss"), ("t2s_ce", "t2s_ce_loss"),
                          ("s2t", "s2t_kd_loss"), ("agree", "t2s_agreement")):
            self.assertAlmostEqual(float(info[name]), log[key][0], places=4, msg=name)
        for a, b in zip(gradients(model, value), expected):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)
        return stride, float(aux)

    def test_on_policy(self, *_):
        """CE on one set of responses, KD and alignment on another, as op_input_batch does."""
        for method in ("base", "impact"):
            cfg = fast.Config(student=str(self.root / "s"), teacher=str(self.root / "t"), data=str(self.root),
                              weight=.7, layers=2, ridge=2., method=method, objective="reverse_kl")
            args = fast.reference_args(cfg, dtype="fp32")
            args.teacher_model_type = "gpt2"
            args.max_length, args.max_prompt_length, args.impact_bi_calib_samples = LENGTH, PROMPT, 3
            model = Distiller(args, CPU).eval()
            sampled = [dict(a, output=b["output"]) for a, b in zip(self.rows, self.rows[1:] + self.rows[:1])]
            batches = []
            for rows in (sampled, self.rows):  # the calibration prompts come from the last file
                (self.root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                ds = DistillDataset(args, "train", model.student_tokenizer, model.teacher_tokenizer)
                batches.append(ds.collate([ds[i] for i in range(len(rows))]))
            own, batch = batches
            batch["label_batch"]["loss_denom"] = batch["label_batch"]["loss_mask"].sum()
            for key in ("input_batch", "teacher_input_batch", "label_batch", "teacher_label_batch"):
                batch[f"op_{key}"] = own[key]
            # The IMPACT criterion reads offsets of the reference text here. Give it the sampled one.
            batch["raw_texts"], batch["teacher_label_batch"] = own.get("raw_texts"), own["teacher_label_batch"]
            criterion = build_criterion(args)
            loss, _ = model(criterion, batch, {})
            expected = gradients(model, loss)

            tokenizers, impact = (model.student_tokenizer, model.teacher_tokenizer), method == "impact"
            make = lambda rows: fast.Examples([r["prompt"] for r in rows], [r["output"] for r in rows],
                                              *tokenizers, impact=impact)
            examples, other = make(self.rows), make(sampled)
            pairs, projection = [], None
            if impact:
                with patch.object(fast, "load_impact_calib_prompts",
                                  lambda path, max_samples: [r["prompt"] for r in self.rows[:3]]):
                    pairs = fast.select_pairs(cfg, model, CPU)
                projection = criterion.impact._W_proj
            cache = fast.TeacherCache(other, model.teacher_model, [projection] * len(pairs), pairs, method, CPU,
                                      "cpu", torch.float32)
            objective = fast.Objective(cfg, model, examples, pairs, CPU)
            every = range(len(self.rows))
            tokens = sum(len(r["s"]) - r["ps"] for r in examples.rows)
            ce, _, _ = objective(objective.collate(every, None), tokens, distill=False)
            kd, aux, _ = objective(objective.collate(every, cache, examples=other), tokens, reference=False)
            value = ce + kd + cfg.weight * aux
            with self.subTest(method=method):
                torch.testing.assert_close(value, loss, rtol=1e-5, atol=1e-5)
                for a, b in zip(gradients(model, value), expected):
                    torch.testing.assert_close(a, b, rtol=1e-4, atol=2e-6)

    def test_unfinished_responses(self, *_):
        """Without EOS the last token is only a label, so no index may point at it or beyond."""
        s_tok, t_tok = (AutoTokenizer.from_pretrained(self.root / n) for n in "st")
        prompts, texts = [r["prompt"] for r in self.rows], [r["output"] for r in self.rows]
        ended = fast.Examples(prompts, texts, s_tok, t_tok, impact=True)
        cut = fast.Examples(prompts, texts, s_tok, t_tok, impact=True, finished=[False] * len(texts))
        for a, b in zip(ended.rows, cut.rows):
            self.assertLessEqual(len(b["s"]), len(a["s"]))
            for at, key in (("bound_s", "s"), ("bound_t", "t"), ("align_t", "t")):
                self.assertTrue((b[at] < len(b[key]) - 1).all(), at)
            self.assertTrue((b["align_s"] < len(b["s"]) - b["ps"]).all())
            if len(a["s"]) < LENGTH:
                self.assertEqual(a["s"][-1], s_tok.eos_token_id)
                self.assertEqual(a["s"][:-1].tolist(), b["s"].tolist())

    def test_prompt_boundaries(self, *_):
        """Both models have read exactly the same text at every boundary of the wider scopes."""
        s_tok, t_tok = (AutoTokenizer.from_pretrained(self.root / n) for n in "st")
        prompts, texts = [r["prompt"] for r in self.rows], [r["output"] for r in self.rows]
        with patch.object(fast, "MAX_PROMPT", 200), patch.object(fast, "MAX_LENGTH", 400):
            made = {k: fast.Examples(prompts, texts, s_tok, t_tok, scope=k).rows for k in ("response", "prompt", "full")}
            truncated = 0
            for i, (prompt, text) in enumerate(zip(prompts, texts)):
                part, whole = made["prompt"][i], made["full"][i]
                cut = max(len(tok(prompt)["input_ids"]) for tok in (s_tok, t_tok)) > 200
                truncated += cut
                if cut:
                    self.assertEqual(whole["bound_s"].tolist(), made["response"][i]["bound_s"].tolist())
                else:
                    n = len(part["bound_s"])
                    self.assertEqual(whole["bound_s"][:n].tolist(), part["bound_s"].tolist())
                    self.assertEqual(whole["bound_s"][n - 1:].tolist(), made["response"][i]["bound_s"].tolist())
                for row in (part, whole):
                    self.assertTrue((torch.tensor(row["bound_s"]).diff() > 0).all())
                    self.assertTrue((torch.tensor(row["bound_t"]).diff() > 0).all())
                    if not cut:  # decoding both prefixes must give the same text
                        for a, b in zip(row["bound_s"].tolist(), row["bound_t"].tolist()):
                            self.assertEqual(s_tok.decode(row["s"][:a + 1]), t_tok.decode(row["t"][:b + 1]))
            self.assertGreater(len(prompts) - truncated, 2)

    def test_segments(self, *_):
        """The likelihood term against a direct implementation with autograd, for every segment."""
        for kind in ("forward_kl", "reverse_kl", "skewed_forward_kl", "skewed_reverse_kl"):
            cfg = fast.Config(student=str(self.root / "s"), teacher=str(self.root / "t"), data=str(self.root),
                              method="base", segments=.7, segment_objective=kind, kd_rate=1.)
            args = fast.reference_args(cfg, dtype="fp32")
            args.teacher_model_type = "gpt2"
            model = Distiller(args, CPU).eval()
            s_tok, t_tok = model.student_tokenizer, model.teacher_tokenizer
            examples = fast.Examples([r["prompt"] for r in self.rows], [r["output"] for r in self.rows], s_tok, t_tok)
            cache = fast.TeacherCache(examples, model.teacher_model, None, [], "base", CPU, "cpu", torch.float32,
                                      budget=150)
            plain = fast.Objective(replace(cfg, segments=0.), model, examples, [], CPU)
            objective = fast.Objective(cfg, model, examples, [], CPU)
            every = range(len(self.rows))
            without, _, info = plain(plain.collate(every, cache), 1)
            value, _, _ = objective(objective.collate(every, cache), 1)

            covered, total, loss = 0, 0, 0.
            for r in examples.rows:
                s, t = torch.tensor(r["s"]), torch.tensor(r["t"])
                own = model.student_model(s[None]).logits[0].log_softmax(-1)
                other = model.teacher_model(t[None]).logits[0].log_softmax(-1).detach()
                aligned = set((r["align_s"] + r["ps"]).tolist())
                for a, b, c, d in r["segments"].tolist():
                    self.assertFalse(set(range(a, b)) <= aligned)
                    if "\ufffd" not in s_tok.decode(s[a:b]):
                        self.assertEqual(s_tok.decode(s[a:b]), t_tok.decode(t[c:d]))
                    q = sum(own[p - 1, s[p]] for p in range(a, b)).exp()
                    p = sum(other[p - 1, t[p]] for p in range(c, d)).exp()
                    if kind.startswith("skewed"):
                        first, second = (q, p) if kind == "skewed_reverse_kl" else (p, q)
                        second = cfg.skew * first + (1 - cfg.skew) * second
                    else:
                        first, second = (q, p) if kind == "reverse_kl" else (p, q)
                    loss = loss + first * (first / second).log() + (1 - first) * ((1 - first) / (1 - second)).log()
                    covered += len(set(range(a, b)) - aligned)
                    total += 1
            self.assertGreater(total, 10)
            with torch.no_grad():
                labels = objective.table[model.teacher_model.lm_head(cache.final).argmax(-1)]
            expected = cfg.segments * loss / labels.ne(-100).sum()
            with self.subTest(kind=kind):
                torch.testing.assert_close((value - without).float(), expected.float(), rtol=1e-3, atol=1e-6)
                params = list(model.student_model.parameters())
                difference = [a - b for a, b in zip(torch.autograd.grad(value, params), torch.autograd.grad(without, params))]
                for a, b in zip(difference, torch.autograd.grad(expected, params)):
                    torch.testing.assert_close(a, b, rtol=1e-2, atol=2e-6)

    def test_packed_states_are_those_of_single_sequences(self, *_):
        cfg = fast.Config(student=str(self.root / "s"), teacher=str(self.root / "t"), data=str(self.root), method="base")
        args = fast.reference_args(cfg, dtype="fp32")
        args.teacher_model_type = "gpt2"
        model = Distiller(args, CPU).eval()
        examples = fast.Examples([r["prompt"] for r in self.rows], [r["output"] for r in self.rows],
                                 model.student_tokenizer, model.teacher_tokenizer)
        batch = fast.Objective(cfg, model, examples, [], CPU).collate(range(len(self.rows)), None)
        self.assertLess(len(batch["ids"]), len(self.rows))  # some sequences share a row
        states = fast.packed_states(model.student_model, batch["ids"], batch["position"], batch["owner"])
        for b, r in enumerate(examples.rows):
            ids = torch.tensor(r["s"][:-1])[None]
            own = batch["owner"].eq(b)
            self.assertEqual(batch["ids"][own].tolist(), ids[0].tolist())
            for a, b in zip(states, model.student_model.base_model(ids, output_hidden_states=True).hidden_states):
                torch.testing.assert_close(a[own], b[0], rtol=1e-4, atol=1e-5)

    def test_hardened_teacher_is_label_training(self, *_):
        """SRKL to a one-hot target has a closed form in the probability q of the label."""
        logits, label = torch.randn(7, 30) * 3, torch.arange(7)
        cfg = fast.Config(objective="skewed_reverse_kl", kd_temperature=2., skew=.1)
        loss, _ = fast.Divergence(cfg)(logits, fast.one_hot_logits(logits, label), torch.ones(7))
        q = (logits / 2).softmax(-1)[label, label]
        expected = q * (q / (.1 * q + .9)).log() + (1 - q) * torch.tensor(10.).log()
        torch.testing.assert_close(loss, expected.sum(), rtol=1e-4, atol=1e-5)

    def test_base(self, *_):
        for objective in ("forward_kl", "reverse_kl", "adaptive_kl", "skewed_forward_kl",
                          "skewed_reverse_kl"):
            with self.subTest(objective=objective):
                self.compare(method="base", objective=objective)

    def test_impact(self, *_):
        self.compare(method="impact")

    def test_plugin(self, *_):
        """The criterion with IMPACT and `--alignment ppd` is the trainer's PPD with the fitted maps."""
        for seed in (10, 11):
            self.compare(method="ppd", projection="procrustes", calibration=5, seed=seed, plugin=True)

    def test_lora(self, *_):
        for method in ("base", "ppd", "impact"):
            with self.subTest(method=method):
                self.compare(method=method, lora=4, lora_alpha=8)

    def test_ppd(self, *_):
        strides = set()
        for mode in ("paired", "single", "separate", "multiscale"):
            for seed in (10, 11, 12) if mode == "multiscale" else (10,):
                with self.subTest(mode=mode, seed=seed):
                    stride, aux = self.compare(method="ppd", mode=mode, seed=seed)
                    self.assertGreater(aux, 0)
                    strides.add(stride)
        self.assertEqual(strides, {1, 2})


    def test_window(self, *_):
        """A window of w increments compares their concatenations. Widths 1 and 2 are the modes single and paired."""
        pairs = [(1, 1, .3), (3, 2, .7)]
        cfg = fast.Config(student=str(self.root / "s"), teacher=str(self.root / "t"), data=str(self.root),
                          method="ppd", layers=2)
        args = fast.reference_args(cfg, dtype="fp32")
        args.teacher_model_type = "gpt2"
        model = Distiller(args, CPU).eval()
        examples = fast.Examples([r["prompt"] for r in self.rows], [r["output"] for r in self.rows],
                                 model.student_tokenizer, model.teacher_tokenizer)
        maps = fast.calibrate_projections("procrustes", model.student_model, model.teacher_model, examples, pairs,
                                          CPU, len(examples))
        cache = fast.TeacherCache(examples, model.teacher_model, maps, pairs, "ppd", CPU, "cpu", torch.float32)

        def loss(**options):
            objective = fast.Objective(replace(cfg, **options), model, examples, pairs, CPU)
            return float(objective(objective.collate(range(len(examples)), cache), 1)[1])

        def direct(width):
            total = 0.
            for r in examples.rows:
                hs = fast.forward_padded(model.student_model, [r["s"]], CPU, True).hidden_states
                ht = fast.forward_padded(model.teacher_model, [r["t"]], CPU, True).hidden_states
                for (l, m, weight), w in zip(pairs, maps):
                    ds = hs[m][0, r["bound_s"]].float().diff(dim=0)
                    dt = ht[l][0, r["bound_t"]].float().diff(dim=0) @ w
                    terms = [1 - torch.nn.functional.cosine_similarity(ds[a:a + width].reshape(-1),
                                                                       dt[a:a + width].reshape(-1), dim=0)
                             for a in range(len(ds) - width + 1)]
                    total += weight * float(sum(terms)) / max(len(terms), 1)
            return total / len(examples)

        self.assertAlmostEqual(loss(window=1), loss(mode="single"), places=6)
        self.assertNotAlmostEqual(loss(window=1), loss(), places=4)
        for width in (1, 2, 4, 8):
            self.assertAlmostEqual(loss(window=width), direct(width), places=5)

    def test_alignment_report(self, *_):
        """The report repeats the training loss on held-out rows and splits it into its two parts."""
        data = self.root / "report"
        data.mkdir(exist_ok=True)
        for name in ("train", "dev"):
            (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
        pairs = [(1, 1, .3), (3, 2, .7)]
        options = dict(initial=self.root / "s", teacher=self.root / "t", data=data, pairs=pairs, batch=3,
                       device="cpu", dtype=torch.float32)
        result = alignment_report.report({"copy": self.root / "s"}, **options)
        first, copy = result["students"]["initial"], result["students"]["copy"]
        self.assertEqual(first, copy)

        cfg = fast.Config(student=str(self.root / "s"), teacher=str(self.root / "t"), data=str(data),
                          method="ppd", layers=2)
        args = fast.reference_args(cfg, dtype="fp32")
        args.teacher_model_type = "gpt2"
        model = Distiller(args, CPU).eval()
        examples = fast.Examples([r["prompt"] for r in self.rows], [r["output"] for r in self.rows],
                                 model.student_tokenizer, model.teacher_tokenizer)
        maps = fast.calibrate_projections("procrustes", model.student_model, model.teacher_model, examples, pairs,
                                          CPU, len(examples))
        windows = sum(len(r["bound_s"]) > 2 for r in examples.rows)
        self.assertEqual(result["with_window"], windows)
        for mode in ("paired", "separate"):
            cfg.mode = mode
            cache = fast.TeacherCache(examples, model.teacher_model, maps, pairs, "ppd", CPU, "cpu", torch.float32)
            objective = fast.Objective(cfg, model, examples, pairs, CPU)
            _, aux, _ = objective(objective.collate(range(len(examples)), cache), 1)
            # The training loss counts examples without a window as zero.
            self.assertAlmostEqual(first["procrustes"][mode] * windows / len(examples), float(aux), places=5)
        for kind in ("procrustes", "vocab"):
            self.assertAlmostEqual(first[kind]["paired"], first[kind]["magnitude"] + first[kind]["direction"], places=5)

        # Without trained students, the cosines of single rows average to those of the layers.
        self.assertNotIn("cosine_by_example", first["vocab"])
        alone = alignment_report.report({}, per_example=True, **options)
        self.assertEqual(set(alone["students"]), {"initial"})
        mine = alone["students"]["initial"]
        self.assertEqual(mine["examples_used"], [i for i, r in enumerate(examples.rows) if len(r["bound_t"]) >= 2])
        for kind in ("procrustes", "vocab"):
            each = torch.tensor(mine[kind]["cosine_by_example"])
            self.assertEqual(tuple(each.shape), (len(mine["examples_used"]), len(pairs)))
            self.assertTrue(torch.allclose(each.mean(0), torch.tensor(first[kind]["cosine_by_layer"]), atol=1e-4))


class WindowTests(unittest.TestCase):
    def test_parts(self):
        torch.manual_seed(0)
        s, t = torch.randn(5, 7, 4), torch.randn(5, 7, 4)
        terms = alignment_report.window_terms(s, t)
        a, b = torch.cat([s[:, :-1], s[:, 1:]], -1), torch.cat([t[:, :-1], t[:, 1:]], -1)
        torch.testing.assert_close(terms["paired"], 1 - torch.nn.functional.cosine_similarity(a, b, dim=-1))

        def share(x):
            squares = torch.stack([x[:, :-1].square().sum(-1), x[:, 1:].square().sum(-1)])
            return squares / squares.sum(0)
        hellinger = (share(s).sqrt() - share(t).sqrt()).square().sum(0) / 2
        torch.testing.assert_close(terms["magnitude"], hellinger)

    def test_exchanged_lengths(self):
        """The example of the paper: same directions, lengths (1, 3) and (3, 1)."""
        u = torch.tensor([1., 0.])
        terms = alignment_report.window_terms(torch.stack([3 * u, u]), torch.stack([u, 3 * u]))
        self.assertAlmostEqual(float(terms["paired"]), .4, places=6)
        self.assertAlmostEqual(float(terms["magnitude"]), .4, places=6)
        self.assertAlmostEqual(float(terms["separate"]), 0, places=6)
        self.assertAlmostEqual(float(terms["drift"]), 2 * 1.0986123, places=5)


class ProjectionTests(unittest.TestCase):
    def test_procrustes_recovers_a_rotation(self):
        """If the student states are a rotated part of the teacher states, the map finds it."""
        torch.manual_seed(0)
        teacher_states = torch.randn(6, 4000, 12)
        rotation = torch.linalg.qr(torch.randn(12, 12))[0][:, :5]
        bounds = torch.arange(0, 3999, 2).numpy()
        rows = [{"s": None, "t": None, "bound_s": bounds, "bound_t": bounds}] * 6
        states = {"t": teacher_states, "s": teacher_states @ rotation}
        fake = lambda model, sequences, device, hidden: type("Out", (), {"hidden_states": [states[model.name]]})
        model = lambda name: type("Model", (), {"name": name, "eval": lambda self: None})()
        with patch.object(fast, "forward_padded", fake):
            for kind in ("procrustes", "ridge"):
                found, = fast.calibrate_projections(kind, model("s"), model("t"), type("E", (), {"rows": rows}),
                                                    [(0, 0, 1.)], CPU, 6, batch=6)
                image = teacher_states @ found
                cosine = torch.nn.functional.cosine_similarity(image, states["s"], dim=-1)
                self.assertGreater(cosine.mean(), .99, kind)
                if kind == "procrustes":
                    torch.testing.assert_close(found.T @ found, torch.eye(5), atol=1e-5, rtol=0)


class OptimizerTests(unittest.TestCase):
    def test_matches_torch(self):
        """Flat masters follow clip_grad_norm_ + AdamW + cosine annealing on the parameters."""
        self.compare(2)

    def test_matches_torch_in_parts(self):
        """The same for a model with more elements than one tensor may have."""
        with patch.object(fast.FlatAdamW, "LIMIT", 10):
            self.compare(4)

    def compare(self, tensors):
        torch.manual_seed(0)
        make = lambda: torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
        a, b = make(), make()
        b.load_state_dict(a.state_dict())
        x, y = torch.randn(32, 6), torch.randn(32, 3)
        split = lambda m: [[m[0].weight, m[2].weight], [m[0].bias, m[2].bias]]
        groups = [(split(a)[0], 1e-2, .01), (split(a)[1], 2e-2, 0.)]
        engine = fast.FlatAdamW(groups, 20, clip=.5, averages=(0., 2.))
        self.assertEqual(len(engine.masters()), tensors)
        iterates = []
        adam = torch.optim.AdamW([{"params": split(b)[0], "lr": 1e-2, "weight_decay": .01},
                                  {"params": split(b)[1], "lr": 2e-2, "weight_decay": 0.}])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(adam, T_max=20, eta_min=1e-7)
        for step in range(20):
            (a(x) - y).square().sum().backward()
            engine.step()
            adam.zero_grad()
            (b(x) - y).square().sum().backward()
            torch.nn.utils.clip_grad_norm_(b.parameters(), .5)
            adam.step()
            schedule.step()
            iterates.append([p.detach().clone() for p in a.parameters()])
            if step == 9:  # a resumed run continues identically
                state = engine.state()
                engine = fast.FlatAdamW(groups, 20, clip=.5, averages=(0., 2.))
                engine.load(state)
        mean = [torch.stack(p).mean(0) for p in zip(*iterates)]
        last = [p.detach().clone() for p in a.parameters()]
        for average, expected in ((0., mean), (None, last)):
            engine.use(average)
            for p, q in zip(a.parameters(), expected):
                torch.testing.assert_close(p.detach(), q, rtol=1e-4, atol=1e-6)
        for p, q in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)


class StepLogTests(unittest.TestCase):
    def test_a_broken_run_ends(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "steps.jsonl"
            log = fast.StepLog(path, 0, block=3)
            for step, value in enumerate((1., float("nan"), 2.), 1):
                row = {"step": step}, {"loss": torch.tensor(value), "gnorm": torch.tensor(1.)}
                if step < 3:
                    log.add(*row)
            with self.assertRaisesRegex(FloatingPointError, "step 2"):
                log.add(*row)
            self.assertEqual(len(path.read_text().splitlines()), 3)


def fake_bi_scores(teacher, *_, **__):
    return torch.linspace(1, 2, teacher.config.num_hidden_layers)


@patch.object(dist, "get_rank", return_value=0)
@patch.object(dist, "get_world_size", return_value=1)
@patch.object(fast, "MAX_LENGTH", LENGTH)
@patch.object(fast, "MAX_PROMPT", PROMPT)
@patch.object(fast_eval, "MAX_PROMPT", PROMPT)
@patch.object(fast, "calibrate_bi_scores_offline", fake_bi_scores)
class RunTests(unittest.TestCase):
    """The whole training function on tiny models. It runs every branch that the suites use."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(5)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        data, _ = sample_rows()
        texts = [r["output"] for r in data]
        make_model(cls.root / "s", texts, 24, 308, 2)
        make_model(cls.root / "t", texts, 32, 400, 3)
        rows = [r for r in data if r["input"]][:8] + [r for r in data if not r["input"]][:9]
        for name in ("dolly/train", "dolly/dev", "ood_dev/uinst2k", "ood_dev/sni_train", "ood_dev/dialogsum"):
            path = cls.root / f"data/{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        cls.extra = cls.root / "data/dolly/branch.jsonl"
        cls.extra.write_text("".join(json.dumps({"prompt": r["prompt"], "output": r["output"][::-1]}) + "\n"
                                     for r in rows[:7]), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def config(self, name, **options):
        base = dict(student=str(self.root / "s"), teacher=str(self.root / "t"), data=str(self.root / "data/dolly"),
                    out=str(self.root / name), layers=2, batch=4, epochs=3, dev_start=2, dev_limit=3, eval_batch=4,
                    final_dev_seeds=1, test=False, log_every=2, calibration=8)
        return fast.Config(**{**base, **options})

    def run_config(self, cfg, shared=None):
        original = fast.reference_args
        def arguments(*args, **options):  # the tiny teacher is a GPT-2 as well
            made = original(*args, **options)
            made.teacher_model_type = "gpt2"
            return made
        sample = fast.generate
        short = lambda *args, **options: sample(*args, **options, max_new_tokens=20)
        with patch.object(fast, "reference_args", arguments), patch.object(fast, "generate", short), \
                patch.object(fast_eval, "generate", short):
            return fast.run(cfg, shared=shared)

    def test_every_branch_finishes(self, *_):
        cases = {
            "base": dict(method="base", average="1,4", kd_rate=1., schedule="constant", freeze_embeddings=True),
            "paired": dict(projection="procrustes", average=2, diagnose=2, weight=5., accumulation=2, segments=1.,
                           extra=str(self.extra)),
            "policy": dict(mode="separate", projection="ridge", on_policy=.6, unknown="first",
                           scope="full", layer_pairs="2-1,3-2"),
            "impact": dict(method="impact", harden=True, on_policy=1., on_policy_after=0, objective="skewed_reverse_kl"),
            "lora": dict(lora=4, average="1", projection="procrustes"),
            "labels": dict(method="base", kd_rate=0., dev_start=3, lr=5e-3),
            "labels_lora": dict(method="base", kd_rate=0., dev_start=3, lora=4, lr=5e-3),
        }
        for name, options in cases.items():
            with self.subTest(name=name):
                result = self.run_config(self.config(name, **options))
                self.assertEqual(len(result["history"]), 3)
                self.assertGreaterEqual(result["best"]["score"], 0)
                if name.startswith("labels"):
                    self.assertEqual(result["best"]["score"], result["dev"]["avg"])
                    self.assertNotIn("t2s", result["history"][0])
                    self.assertLess(result["history"][-1]["ce"], result["history"][0]["ce"])
                before, after = (AutoModelForCausalLM.from_pretrained(p).transformer
                                 for p in (self.root / "s", self.root / name / "best"))
                for part in ("wte.weight", "wpe.weight", "h.0.mlp.c_fc.weight", "h.0.attn.c_attn.weight"):
                    # The student is trained in BF16, so loading alone rounds its weights.
                    same = torch.equal(*(m.get_parameter(part).bfloat16() for m in (before, after)))
                    fixed = "freeze_embeddings" in options and not part.startswith("h.")
                    self.assertEqual(same, fixed or "lora" in options and "c_attn" not in part, part)

    def test_runs_can_share_their_preparation(self, *_):
        """Each run gives the same result after others in one process as it does alone."""
        cases = [("base", dict(method="base")), ("base2", dict(method="base", seed=11, kd_rate=1.)),
                 ("ppd", dict(projection="procrustes")), ("ppd2", dict(projection="procrustes", weight=2., lora=4)),
                 ("impact", dict(method="impact")), ("back", dict(method="base", lora=4)),
                 ("policy", dict(method="base", lora=4, on_policy=1.)), ("last", dict(method="base", unknown="first"))]
        shared, original, built = {}, fast.TeacherCache, []

        class Counted(original):
            def __init__(self, *args, **options):
                built.append(args[4])
                super().__init__(*args, **options)

        options = dict(epochs=2, dev_start=2, keep=False)
        with patch.object(fast, "TeacherCache", Counted):
            together = [self.run_config(self.config(f"together/{n}", **options, **o), shared) for n, o in cases]
        self.assertEqual(built, ["base", "ppd", "impact", "base", "base"])  # the last one holds sampled responses
        for (name, o), got in zip(cases, together):
            alone = self.run_config(self.config(f"alone/{name}", **options, **o))
            self.assertFalse((self.root / f"together/{name}/best").exists())
            for key in {"ce", "t2s_ce", "t2s", "s2t", "aux"} & set(alone["history"][-1]):
                with self.subTest(name=name, key=key):  # repeated runs differ by rounding on the CPU
                    self.assertAlmostEqual(got["history"][-1][key], alone["history"][-1][key], places=3)

    def test_resume_continues_the_same_run(self, *_):
        whole = self.run_config(self.config("whole", mode="multiscale", average="1"))
        with patch.object(fast.Path, "unlink"):  # keep state.pt of the first two epochs
            self.run_config(self.config("parts", mode="multiscale", average="1", save_every=2))
        resumed = self.run_config(self.config("parts", mode="multiscale", average="1", save_every=2))
        for name in ("aux", "ce", "gnorm"):
            self.assertAlmostEqual(resumed["history"][-1][name], whole["history"][-1][name], places=3, msg=name)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(3)
        cls.tmp = tempfile.TemporaryDirectory()
        data, cls.rows = sample_rows()
        make_model(Path(cls.tmp.name) / "m", [r["output"] for r in data], 24, 308, 2)
        cls.model = AutoModelForCausalLM.from_pretrained(Path(cls.tmp.name) / "m").eval()
        cls.tok = AutoTokenizer.from_pretrained(Path(cls.tmp.name) / "m", padding_side="left")
        cls.qwen = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=308, hidden_size=24, intermediate_size=48, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=96)).eval()
        with torch.no_grad():  # larger weights make the output depend on the context
            for p in [*cls.model.parameters(), *cls.qwen.parameters()]:
                p.mul_(8)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_generation_matches_transformers(self):
        """Greedy decoding, so the two implementations must return identical ids."""
        prompts = [r["prompt"][:n] for r, n in zip(self.rows * 2, range(3, 40, 3))]
        enc = self.tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=30)
        width, lengths = enc["input_ids"].size(1), set()

        def reference(model, ngram, eos):
            config = GenerationConfig(do_sample=False, max_new_tokens=40, no_repeat_ngram_size=ngram,
                                      eos_token_id=eos, pad_token_id=0 if eos is None else eos)
            ids = model.generate(**enc, generation_config=config)[:, width:]
            return torch.nn.functional.pad(ids, (0, 40 - ids.size(1)), value=config.pad_token_id)

        guard = torch.arange(len(prompts)) % 2 == 0
        for model, ngram in itertools.product((self.model, self.qwen), (0, 2, 3, 6)):
            # A random model rarely predicts its EOS. Frequent tokens used as EOS end the
            # responses at different steps and exercise compaction.
            frequent = reference(model, ngram, None).flatten().bincount().topk(5).indices.tolist()
            for eos in frequent:
                banned, plain = reference(model, ngram, eos), reference(model, 0, eos)
                lengths.update(banned.ne(eos).sum(1).tolist())
                for copies, rows in ((1, None), (3, guard)):  # every second prompt without the ban
                    size = fast_eval.GPT2Decoder.row_size(self.model, width + 40) * len(prompts) * copies
                    got = fast_eval.sample_batch(model, enc["input_ids"], enc["attention_mask"], 40, eos, ngram=ngram,
                                                 greedy=True, compact_every=3, copies=copies, guard=rows,
                                                 buffer=torch.empty(size) if model is self.model else None)
                    expected = banned if rows is None else torch.where(rows[:, None], banned, plain)
                    with self.subTest(model=model.config.model_type, ngram=ngram, eos=eos, copies=copies):
                        self.assertTrue(torch.equal(expected.repeat_interleave(copies, 0), got))
        self.assertGreater(len(lengths), 15)  # responses really end at different steps

    def test_ban_replaces_only_the_first_token(self):
        enc = self.tok([r["prompt"][:30] for r in self.rows], return_tensors="pt", padding=True)
        sample = lambda **options: fast_eval.sample_batch(self.qwen, enc["input_ids"], enc["attention_mask"], 8,
                                                          307, greedy=True, **options)
        plain = sample()
        banned = sample(ban=plain[:, 0])
        with torch.no_grad():
            scores = self.qwen(**enc, position_ids=(enc["attention_mask"].cumsum(-1) - 1).clamp_min(0)).logits[:, -1]
        self.assertTrue(torch.equal(banned[:, 0], scores.topk(2).indices[:, 1]))
        forced = torch.cat([enc["input_ids"], banned[:, :1]], 1)
        mask = torch.cat([enc["attention_mask"], torch.ones_like(forced[:, :1])], 1)
        rest = fast_eval.sample_batch(self.qwen, forced, mask, 7, 307, greedy=True)
        self.assertTrue(torch.equal(banned[:, 1:], rest))

    def test_development_score_of_the_original_trainers(self):
        """The score is that of the merged adapter. The student and the random numbers of its training stay as they were."""
        import dev_score
        from peft import LoraConfig, get_peft_model
        base = AutoModelForCausalLM.from_pretrained(Path(self.tmp.name) / "m")
        student = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, lora_dropout=.1, target_modules=["c_attn", "c_proj"],
                                                  fan_in_fan_out=True, task_type="CAUSAL_LM"))
        with torch.no_grad():
            for name, p in student.named_parameters():
                if "lora_" in name:
                    p.normal_(0, .3)
        student.train()
        before, random_state = {k: v.clone() for k, v in student.state_dict().items()}, torch.get_rng_state()
        prompts = [r["prompt"][:30] for r in self.rows]
        seen = []
        def sample(model, tokenizer, prompts, *args, **options):
            seen.append((model, len(prompts)))
            return fast_eval.generate(model, tokenizer, prompts, *args, **options)
        with tempfile.TemporaryDirectory() as folder, patch.object(dev_score, "generate", sample):
            (Path(folder) / "dev.jsonl").write_text("".join(json.dumps({**r, "prompt": p}) + "\n" for r, p in zip(self.rows, prompts)),
                                                    encoding="utf-8")
            args = SimpleNamespace(data_dir=folder, dev_num=2, seed=10, max_length=fast_eval.MAX_PROMPT + 30,
                                   max_prompt_length=fast_eval.MAX_PROMPT)
            got = dev_score.dev_score(args, self.tok, student, 3, batch=8)
            again = dev_score.dev_score(args, self.tok, student, 3, batch=8)
        self.assertEqual(got, again)
        self.assertEqual(len(got["runs"]), 3)
        self.assertAlmostEqual(got["rougeL"], sum(got["runs"]) / 3, places=3)
        self.assertIsNot(seen[0][0], student)
        self.assertEqual(seen[0][1], len(self.rows))  # every row, as in the trainers, whatever --dev-num says
        with self.assertRaises(ValueError):
            dev_score.dev_score(SimpleNamespace(**{**vars(args), "max_prompt_length": 128}), self.tok, student, 3)
        self.assertTrue(student.training)
        self.assertTrue(torch.equal(random_state, torch.get_rng_state()))
        for name, value in student.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]), name)
        student.eval()
        with torch.no_grad():
            enc = self.tok(prompts[0], return_tensors="pt")
            expected, merged = student(**enc).logits, seen[0][0].eval()(**enc).logits
        self.assertTrue(torch.allclose(expected, merged, atol=1e-3, rtol=1e-3))
        self.assertFalse(torch.allclose(expected, self.model(**enc).logits, atol=1e-1))  # the adapter matters

    def test_raw_responses(self):
        """`raw` returns the sampled text unchanged and which responses ended by themselves."""
        prompts = [r["prompt"][:30] for r in self.rows]
        texts, finished = fast_eval.generate(self.model, self.tok, prompts, 1, 3, ngram=0, raw=True,
                                             max_new_tokens=30)
        plain = fast_eval.generate(self.model, self.tok, prompts, 1, 3, ngram=0, max_new_tokens=30)
        self.assertEqual([t.replace("<n>", "\n").strip() for t in texts], plain)
        self.assertTrue(all(isinstance(f, bool) for f in finished))

    def test_rouge_matches_reference(self):
        from rouge_metric import compute_metrics
        answers = [[r["output"], r["prompt"]] for r in self.rows]
        predictions = [r["output"][::2] + " " + r["prompt"][:40] for r in self.rows]
        expected = compute_metrics(predictions, answers)["rougeL"]
        got = 100 * sum(fast_eval._rouge(pair) for pair in zip(predictions, answers)) / len(answers)
        self.assertAlmostEqual(got, expected, places=3)

    def test_rouge_of_single_pairs(self):
        """Every pair of real texts, shuffled words, empty and non-Latin texts gives the library's value."""
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        texts = [r["output"] for r in sample_rows()[0][:40]] + ["", "!?", "the the a the", "Tiếng Việt, Ünïcode"]
        texts += [" ".join(random.Random(i).sample(t.split(), len(t.split()))) for i, t in enumerate(texts)]
        for a, b in itertools.product(texts, texts):
            expected = scorer.score(prediction=a, target=b)["rougeL"].fmeasure
            self.assertEqual(fast_eval._rouge((a, [b])), expected)

    def test_responses_return_to_their_set_and_seed(self):
        """A fake model answers with the prompt, its copy and whether the n-gram ban is on."""
        def echo(model, ids, mask, limit, eos, copies, guard, **_):
            words = [f"{self.tok.decode(x[m.bool()])} copy {c} {'ban' if g else 'free'}"
                     for x, m, g in zip(ids, mask, guard.tolist()) for c in range(copies)]
            out = torch.full((len(words), limit), eos)
            for row, text in enumerate(words):
                text = torch.tensor(self.tok(text)["input_ids"])
                out[row, :len(text)] = text
            return out

        with tempfile.TemporaryDirectory() as folder:
            for name, size in (("a", 5), ("b", 3)):  # the second set is cut to two prompts
                rows = [{"prompt": f"{name} {i} " + r["prompt"][:9 * i], "output": [f"{name} {i}"]}
                        for i, r in zip(range(size), self.rows * 2)]
                (Path(folder) / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            evaluator = fast_eval.Evaluator(folder, workers=1)
            with patch.object(fast_eval, "sample_batch", echo):
                for rows in (1, 4, 100):
                    result = evaluator.run(self.model, self.tok, {"a": "a.jsonl", "b": ("b.jsonl", 2, 0)}, (1, 2, 3),
                                           rows, dump=Path(folder) / "out")
                    for name, seed in itertools.product("ab", (1, 2, 3)):
                        texts = json.loads((Path(folder) / f"out/{name}_s{seed}.json").read_text(encoding="utf-8"))
                        prompts, answers = fast_eval.load_rows(Path(folder) / f"{name}.jsonl", 5 if name == "a" else 2)
                        self.assertEqual(texts, [f"{p} copy {seed - 1} {'ban' if name == 'a' else 'free'}" for p in prompts])
                        score = 100 * sum(fast_eval._rouge(pair) for pair in zip(texts, answers)) / len(answers)
                        self.assertAlmostEqual(result[name]["runs"][seed - 1], score)
            evaluator.close()


if __name__ == "__main__":
    unittest.main()
