"""PPD inside the trainers of the other baselines. CPU.

    python run.py prepare table3
    python -m unittest tests.test_plugin

The baselines have their own copies of several modules, so this file needs a process of its own.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "baselines/code"), str(ROOT), str(ROOT / "baselines"), str(ROOT / "DSKDv2/code"),
                str(ROOT / "baselines/ALM/tokenkit-main")]

from runner import original
from runner.models import STORE

PARSE = """
import json, sys
sys.path.insert(0, sys.argv[1])
from arguments import get_args
for label, line in json.load(sys.stdin).items():
    sys.argv = line
    values = {k: v for k, v in vars(get_args()).items() if isinstance(v, (int, float, str, bool))}
    print("ARGS" + json.dumps([label, values]))
"""


class ArgumentTests(unittest.TestCase):
    def test_every_command_is_accepted(self):
        """The parser of each script knows all options and gets the values of table3.json."""
        entries = {**original.variants(), **original.variants(per_batch=True), original.PRETRAINING: (original.PRETRAINING, {})}
        folders, parsed = {}, {}
        for label, (entry, options) in entries.items():
            line = original.command({"entry": entry, "options": options, "seed": 10}, Path("runs/x"))
            folders.setdefault(str(Path(line[2]).parent), {})[label] = line[2:]
        for folder, lines in folders.items():
            done = subprocess.run([sys.executable, "-c", PARSE, folder], capture_output=True, text=True, input=json.dumps(lines),
                                  env={**os.environ, "PYTHONPATH": str(ROOT / "DSKDv2/code")})
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            parsed.update(json.loads(x[4:]) for x in done.stdout.splitlines() if x.startswith("ARGS"))
        self.assertEqual(set(parsed), set(entries))
        for label, (entry, options) in entries.items():
            with self.subTest(label=label):
                got = parsed[label]
                for key, value in {**original.SETTINGS["runs"][entry]["options"], **options}.items():
                    self.assertIn(got[key.replace("-", "_")], (value, str(value)), key)
                self.assertEqual(got.get("alignment", "impact"), "ppd" if "_PPD" in label else "impact")
                self.assertEqual(got.get("alignment_per_batch", False), label.endswith("_perbatch"))
                self.assertEqual(got["batched_dev_eval"], label != original.PRETRAINING)


@unittest.skipUnless((STORE / "models/teacher_7b/ready").exists() and (STORE / "models/gpt2_xl/ready").exists(),
                     "gpt2_xl and teacher_7b are not prepared")
class BoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.student, cls.teacher = (AutoTokenizer.from_pretrained(STORE / "models" / x) for x in ("gpt2_xl", "teacher_7b"))
        cls.student.pad_token_id = cls.student.eos_token_id
        cls.teacher.eos_token_id = cls.teacher.pad_token_id = 151643
        with (ROOT / "data/dolly/train.jsonl").open(encoding="utf-8") as f:
            cls.rows = [json.loads(next(f)) for _ in range(40)]
        cls.rows += [{"prompt": "x " * 400, "output": "Nice 😀 work, naïve café.\n\nđây"}]

    def module(self):
        from ppd_plugin import PPDModule
        args = SimpleNamespace(max_length=512, max_prompt_length=256, ppd_calibration=4, seed=10, impact_lambda=.3, impact_top_k=4,
                               impact_bi_tau=1., impact_lambda_reg=1., data_dir=str(ROOT / "data/dolly"))
        return PPDModule(args)

    def check(self, student_ids, teacher_ids, texts):
        """The two inputs decode to the same prefix of the response at every boundary."""
        module, windows = self.module(), 0
        for s, t, text in zip(student_ids, teacher_ids, texts):
            at = module.boundaries(self.student, self.teacher, text).tolist()
            for i, j in at:
                own = self.student.decode(s[at[0][0] + 1:i + 1])
                other = self.teacher.decode(t[at[0][1] + 1:j + 1])
                self.assertEqual(own, other)
                self.assertTrue(text.response.startswith(own))
            windows += max(len(at) - 2, 0)
        self.assertGreater(windows, 500)

    def check_prompts(self, batch):
        """The prompts of `generate` in the original trainers are those of trainer/fast_eval.py."""
        for row, ids, mask in zip(self.rows, batch["input_ids"], batch["attention_mask"]):
            expected = self.student(row["prompt"], add_special_tokens=False)["input_ids"][:256]
            self.assertEqual(ids[mask.bool()].tolist(), expected)

    @patch("torch.distributed.get_rank", return_value=0)
    @patch("torch.distributed.get_world_size", return_value=1)
    def test_distillation_batches(self, *_):
        import arguments  # noqa: F401  the package of the baselines
        from data_utils.distill_datasets import DistillDataset
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")
            line = original.command({"entry": "DSKD_IMPACT", "options": {"alignment": "ppd"}, "seed": 10}, Path("runs/x"))
            sys.argv = line[2:]
            args = arguments.get_args()
            args.data_dir = folder
            data = DistillDataset(args, "train", self.student, {"qwen": self.teacher})
            model, _, prompts = data.collate([data[i] for i in range(len(data))])
        self.check(model["input_ids"], model["teacher_qwen_input_ids"], model["raw_texts"])
        self.check_prompts(prompts)

    def test_alm_batches(self):
        import numpy as np
        import distillation_alm as alm
        args = SimpleNamespace(max_length=512, max_prompt_length=256, model_type="gpt2", teacher_model_type="qwen", alm_bias_threshold=.1)
        collate = alm.ALMCollator(self.student, self.teacher, None, None, None, None, args)
        with patch.object(alm, "get_unconstrained_alignments", lambda **_: (np.zeros(1), np.zeros(1))):
            model, _, prompts = collate(self.rows)
        self.check(model["input_ids"], model["teacher_qwen_input_ids"], model["raw_texts"])
        self.check_prompts(prompts)


if __name__ == "__main__":
    unittest.main()
