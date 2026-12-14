"""OPT and Llama students against the original code, with the real tokenizers. CPU.

    python run.py prepare tinyllama opt
    python -m unittest tests.test_families

Models are random and tiny. The tokenizers come from `store/models`, so the tests are skipped before `prepare`.
"""
import itertools
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "trainer"), str(ROOT / "DSKDv2/code"), str(ROOT / "tests")]

import fast_distill as fast
import fast_eval
import families
import test_equivalence as reference
from runner.models import STORE
from tiny import network, with_real_tokenizer

MODELS = STORE / "models"


def prepared(*names):
    missing = [name for name in names if not (MODELS / name / "ready").exists()]
    return unittest.skipIf(missing, f"not prepared: {', '.join(missing)}")


class Pair:
    """The comparisons of ObjectiveTests for another pair."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        _, cls.rows = reference.sample_rows()
        with_real_tokenizer(cls.root / "s", MODELS / cls.student, cls.student_kind, 24, 2)
        with_real_tokenizer(cls.root / "t", MODELS / cls.teacher, cls.teacher_kind, 32, 3)

    def test_reports(self, *_):
        """The analyses of held-out text run for this pair, with the layers that Block Influence chooses."""
        import alignment_report
        import structure_report
        data = self.root / "data"
        data.mkdir(exist_ok=True)
        rows, _ = reference.sample_rows()
        for name, part in (("train", rows[:24]), ("dev", rows[24:40])):
            (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part), encoding="utf-8")
        options = dict(layers=2, limit=16, batch=4, device="cpu", dtype=torch.float32,
                       student_type=self.student_type, teacher_type=self.teacher_type)
        initial, teacher = str(self.root / "s"), str(self.root / "t")
        aligned = alignment_report.report({"again": initial}, initial, teacher, str(data), calibration=24, **options)
        shaped = structure_report.structure({"again": initial}, initial, teacher, str(data), **options)
        for result in (aligned, shaped):
            self.assertEqual(len(result["layers"]), 2)
            self.assertGreater(result["examples"], 0)
            self.assertEqual(result["students"]["initial"], result["students"]["again"])  # the same checkpoint
        self.assertGreater(aligned["with_window"], 0)
        self.assertTrue(math.isfinite(aligned["students"]["initial"]["nll"]))

    def test_base(self, *_):
        for objective in ("forward_kl", "skewed_reverse_kl"):
            with self.subTest(objective=objective):
                self.compare(method="base", objective=objective)

    def test_impact(self, *_):
        self.compare(method="impact")

    def test_ppd(self, *_):
        for mode in ("paired", "separate"):
            with self.subTest(mode=mode):
                _, aux = self.compare(method="ppd", mode=mode)
                self.assertGreater(aux, 0)

    def test_lora(self, *_):
        self.compare(method="ppd", lora=4, lora_alpha=8)

    def test_boundaries_are_prefixes(self, *_):
        """Both models have read the same part of the response at a shared boundary."""
        data, rows = reference.sample_rows()
        s_tok, t_tok = (AutoTokenizer.from_pretrained(self.root / x) for x in "st")
        rows = [r for r in data[:60] + rows if len(r["prompt"]) < 200]
        with patch.object(fast, "MAX_LENGTH", 512), patch.object(fast, "MAX_PROMPT", 256):
            examples = fast.Examples([r["prompt"] for r in rows], [r["output"] for r in rows], s_tok, t_tok)
        for r, example in zip(rows, examples.rows):
            texts = []
            for tok, ids, at in ((s_tok, example["s"], example["bound_s"]), (t_tok, example["t"], example["bound_t"])):
                prompt = tok.decode(ids[:at[0] + 1], clean_up_tokenization_spaces=False)
                parts = [tok.decode(ids[at[0] + 1:p + 1], clean_up_tokenization_spaces=False).strip() for p in at[1:]]
                self.assertEqual(prompt.strip(), r["prompt"].strip())
                texts.append(parts)
            self.assertEqual(*texts)
            self.assertGreaterEqual(len(texts[0]), 1)
            self.assertTrue(all(r["output"].strip().startswith(x) for x in texts[0]))

    def test_unknown_labels(self, *_):
        """`first` and `drop` replace the unknown token that the original code teaches."""
        s_tok, t_tok = (AutoTokenizer.from_pretrained(self.root / x) for x in "st")
        tables = {u: fast.token_map(s_tok, t_tok, len(t_tok), u) for u in ("eos", "first", "drop")}
        lost = tables["drop"].eq(-100)
        self.assertTrue(lost.any())
        self.assertTrue(tables["eos"][lost].eq(s_tok.unk_token_id).float().mean() > .9)
        known = tables["first"][lost].ne(-100)
        self.assertGreater(float(known.float().mean()), .9)
        self.assertFalse(tables["first"][lost][known].eq(s_tok.unk_token_id).any())


def like(cls):
    """Copy of the original tests whose own cases are replaced by those of Pair."""
    @patch.object(dist, "get_rank", return_value=0)
    @patch.object(dist, "get_world_size", return_value=1)
    @patch.object(dist, "all_reduce", return_value=None)
    @patch.object(fast, "MAX_LENGTH", reference.LENGTH)
    @patch.object(fast, "MAX_PROMPT", reference.PROMPT)
    class Tests(cls, reference.ObjectiveTests):
        pass
    for name in dir(reference.ObjectiveTests):
        if name.startswith("test_") and name not in dir(cls) and name != "test_packed_states_are_those_of_single_sequences":
            setattr(Tests, name, None)
    Tests.__name__ = Tests.__qualname__ = cls.__name__
    return Tests


@prepared("tinyllama", "teacher_mistral")
@like
class TinyLlamaTests(Pair):
    student, student_kind, student_type = "tinyllama", "llama", "tinyllama"
    teacher, teacher_kind, teacher_type = "teacher_mistral", "mistral", "mistral"


@prepared("opt", "teacher_7b")
@like
class OptTests(Pair):
    student, student_kind, student_type = "opt", "opt", "opt"
    teacher, teacher_kind, teacher_type = "teacher_7b", "qwen2", "qwen"


class GenerationTests(unittest.TestCase):
    """The preallocated cache returns the tokens of `generate` for every family."""

    def test_greedy(self):
        torch.manual_seed(3)
        prompts = [torch.randint(5, 300, (n,)) for n in (4, 9, 17, 25, 30)]
        ids, mask = torch.zeros(5, 30, dtype=torch.long), torch.zeros(5, 30, dtype=torch.long)
        for row, p in enumerate(prompts):
            ids[row, 30 - len(p):], mask[row, 30 - len(p):] = p, 1
        for kind in ("gpt2", "opt", "llama", "mistral", "qwen2"):
            model = network(kind, 308).eval()
            with torch.no_grad():
                for p in model.parameters():
                    p.mul_(6)
            for ngram, copies in itertools.product((0, 3), (1, 3)):
                def expected(eos):
                    config = GenerationConfig(do_sample=False, max_new_tokens=40, no_repeat_ngram_size=ngram,
                                              eos_token_id=eos, pad_token_id=0 if eos is None else eos, bos_token_id=None)
                    out = model.generate(input_ids=ids, attention_mask=mask, generation_config=config)[:, 30:]
                    return torch.nn.functional.pad(out, (0, 40 - out.size(1)), value=config.pad_token_id)
                for eos in expected(None).flatten().bincount().topk(3).indices.tolist():
                    size = fast_eval.decoder_class(model).row_size(model, 70) * 5 * copies
                    got = fast_eval.sample_batch(model, ids, mask, 40, eos, ngram=ngram, greedy=True, compact_every=3,
                                                 copies=copies, buffer=torch.empty(size))
                    with self.subTest(kind=kind, ngram=ngram, copies=copies, eos=eos):
                        self.assertTrue(torch.equal(expected(eos).repeat_interleave(copies, 0), got))


class LayoutTests(unittest.TestCase):
    def test_decay_split(self):
        """Normalization weights and biases are the only parameters without decay."""
        for kind in ("gpt2", "opt", "llama"):
            for name, p in network(kind, 50).named_parameters():
                with self.subTest(kind=kind, name=name):
                    self.assertEqual(families.no_decay(name), p.dim() == 1)


if __name__ == "__main__":
    unittest.main()
