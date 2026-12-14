"""Order, choices, restarts and failures of the scheduler, with fake training. No GPU, no network.

    python -m unittest tests.test_runner
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runner import hub, original, report, scheduler, suites


class FakeProcess:
    """Finishes at the third look and writes the results of its runs."""

    def __init__(self, tests, runs):
        self.tests, self.runs, self.looks, self.returncode, self.pid = tests, runs, 0, None, 0

    def poll(self):
        self.looks += 1
        if self.looks == 3:
            self.returncode = 0
            for name, cfg in self.runs:
                folder = scheduler.RUNS / name
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "settings.json").write_text(json.dumps(cfg))
                result = self.tests.result(name, cfg)
                if result is None:
                    (folder / "error.txt").write_text("RuntimeError: no memory")
                    self.returncode = 1
                else:
                    (folder / "result.json").write_text(json.dumps(result))
        return self.returncode


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        store = Path(self.folder.name)
        for target in ((scheduler, "STORE"), (hub, "STORE"), (report, "STORE")):
            patcher = patch.object(*target, store)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(scheduler, "RUNS", store / "runs")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.dev, self.broken, self.started, self.load, self.notes = {}, {}, [], [], []

    def result(self, name, cfg):
        if self.broken.get(name, 0):
            self.broken[name] -= 1
            return None
        label = re.search(r"/([^/]+)_s\d+$", name)
        score = self.dev.get(label[1] if label else name, 20.)
        sets = {k: {"mean": score, "words": 50} for k in report.SETS}
        return {"config": {**cfg, "method": "x"}, "dev": {"avg": score}, "test": {**sets, "avg": score}, "best": {"epoch": 3},
                "seconds": 60, "train_seconds": 50, "peak_gb": 10}

    def run_suites(self, chosen, gpus=("0", "1"), **options):
        self.started, self.load = [], []
        own = scheduler.Scheduler(chosen, gpus, poll=0, **options)

        def spawn(gpu, runs):
            self.started.append((gpu, [name for name, _ in runs]))
            self.load.append([sum(job["share"] for job in own.running if job["gpu"] == g) for g in gpus])
            return FakeProcess(self, runs)
        own.spawn = spawn
        with patch("builtins.print", lambda *a, **k: self.notes.append(" ".join(map(str, a)))), patch.object(scheduler.signal, "signal"), \
                patch.object(own, "stop"):
            failed = own.run()
        return own, failed

    def settings(self, name):
        return json.loads((scheduler.RUNS / name / "settings.json").read_text())

    def test_pair_takes_the_best_recipe_and_weights(self):
        self.dev = {"lr4e-05": 22., "unknown_first": 23., "unknown_drop": 22.5, "kd_rate0.5": 22.1, "longer": 22.6,
                    "ppd3": 24., "impact0.25": 24.}
        own, failed = self.run_suites({"tinyllama": suites.suites()["tinyllama"]})
        self.assertEqual(failed, [])
        final = self.settings("tinyllama_1.1b/final/ppd_s20")
        self.assertEqual([final[k] for k in ("lr", "unknown", "kd_rate", "epochs", "weight", "projection", "seed", "method")],
                         [4e-5, "first", 1., 5, 3., "procrustes", 20, "ppd"])  # 0.5 gains less than the margin
        self.assertEqual([final[k] for k in ("student", "teacher", "student_type", "teacher_type", "data")],
                         ["models/tinyllama", "models/teacher_mistral", "tinyllama", "mistral", "data/dolly"])
        self.assertEqual(self.settings("tinyllama_1.1b/final/impact_s10")["weight"], .25)
        sft = self.settings("tinyllama_1.1b/final/sft_s30")
        self.assertEqual((sft["method"], sft["kd_rate"], sft["lr"], sft["epochs"]), ("base", 0., 4e-5, 5))
        self.assertFalse(self.settings("tinyllama_1.1b/tune_lr/lora_s10")["test"])
        self.assertEqual(sum(len(runs) for _, runs in self.started), 5 + 4 + 6 + 12)
        self.assertEqual({len(names) for _, names in self.started[-4:]}, {3})
        stages = json.loads((Path(self.folder.name) / "reports/tinyllama.json").read_text())
        self.assertEqual([s["stage"].split("/")[1] for s in stages], ["tune_lr", "tune_recipe", "tune_weight", "final"])

    def test_restart_trains_only_what_is_missing(self):
        self.run_suites({"opt": suites.suites()["opt"]})
        (scheduler.RUNS / "opt_2.7b/final/ppd_s20/result.json").unlink()
        self.run_suites({"opt": suites.suites()["opt"]})
        self.assertEqual([names for _, names in self.started], [["opt_2.7b/final/ppd_s20"]])

    def test_other_settings_are_set_aside(self):
        self.run_suites({"ablation": suites.suites((10,))["ablation"]})
        path = scheduler.RUNS / "gpt2_340m/ablation/tau5_s10/settings.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "tau": 4.}))
        self.run_suites({"ablation": suites.suites((10,))["ablation"]})
        self.assertEqual([names for _, names in self.started], [["gpt2_340m/ablation/tau5_s10"]])
        self.assertTrue((scheduler.RUNS / "gpt2_340m/ablation/tau5_s10.old1/result.json").exists())
        self.assertFalse([name for name in hub.finished_runs() if ".old" in name])

    def test_failed_runs(self):
        """One failure is repeated. After the second the setting is left out of the choice."""
        self.dev = {"lr2e-05": 25., "lr1e-05": 24.}
        self.broken = {"opt_2.7b/tune_lr/lr2e-05_s10": 2, "opt_2.7b/tune_lr/lr1e-05_s10": 1}
        _, failed = self.run_suites({"opt": suites.suites()["opt"]})
        self.assertEqual(failed, ["opt_2.7b/tune_lr/lr2e-05_s10"])
        self.assertEqual(self.settings("opt_2.7b/final/base_s10")["lr"], 1e-5)

    def test_a_suite_without_any_result_stops_and_the_others_go_on(self):
        self.broken = {f"opt_2.7b/tune_lr/{x}_s10": 9 for x in ("lr1e-05", "lr2e-05", "lr4e-05", "lora")}
        every = suites.suites((10,))
        own, failed = self.run_suites({name: every[name] for name in ("opt", "ablation", "analysis")})
        self.assertEqual(len(failed), 4)
        self.assertIn("no setting", own.suites[0].error)
        self.assertTrue((scheduler.RUNS / "analysis/judge/mistral/result.json").exists())
        order = [names[0].split("/")[0] for _, names in self.started]
        self.assertGreater(order.index("analysis"), max(i for i, x in enumerate(order) if x == "gpt2_340m"))

    def test_gpus_are_shared_by_table_3_only(self):
        every = suites.suites((10,))
        self.run_suites({name: every[name] for name in ("ablation", "table3")}, share=1 / 3)
        self.assertTrue(all(x <= 1 + 1e-6 for load in self.load for x in load))
        self.assertIn(1, [round(x, 3) for load in self.load for x in load])
        names = [name for _, names in self.started for name in names if "/table3" in name]
        self.assertEqual(names[0], "gpt2_1.5b/table3_pretraining/ResidualKD_s10")
        self.assertEqual(len(names), 1 + 22)

    def test_ablation_has_one_seed_unless_more_are_named(self):
        runs = lambda every: [name for runs in next(every["ablation"][0])["runs"].values() for name in runs]
        one, three = runs(suites.suites()), runs(suites.suites(ablation_seeds=(10, 20, 30)))
        self.assertEqual((len(one), len(three)), (62, 186))
        self.assertTrue(all(name.endswith("_s10") for name in one))

    def test_weighted_runs_join_the_table(self):
        """They start after table3 and stand next to the runs with the same baseline."""
        every = suites.suites()
        self.run_suites({name: every[name] for name in ("table3", "table3_perbatch")})
        names = [name for _, names in self.started for name in names]
        self.assertEqual(len(names), 1 + 22 + 8)
        self.assertTrue(all(name.endswith("_perbatch_s10") for name in names[-8:]))
        with patch.object(report, "repetition", lambda folder: 1.):
            text = (report.write() / "tables.md").read_text(encoding="utf-8")
        labels = [line.split(" | ")[0].strip("| ") for line in text.splitlines() if line.startswith("| ResidualKD")]
        self.assertEqual(labels[:5], [f"ResidualKD{x}" for x in ("", "_IMPACT", "_PPD", "_IMPACT_perbatch", "_PPD_perbatch")])

    def test_names_are_unique_and_complete(self):
        chosen = suites.suites()
        seen = []
        own, _ = self.run_suites(chosen)
        for _, names in self.started:
            seen += names
        self.assertEqual(len(seen), len(set(seen)))
        self.assertTrue(all(suite.done and not suite.error for suite in own.suites))
        self.assertEqual(set(suites.NEEDS), set(chosen))
        models = {cfg[k].split("/")[1] for name in seen for cfg in [self.settings(name)] for k in ("student", "teacher") if k in cfg}
        self.assertLessEqual(models, set(suites.NEEDS["published"]))
        for name, (steps, after) in suites.suites().items():
            self.assertLessEqual(set(after), set(suites.NEEDS))
        with patch.object(report, "repetition", lambda folder: 1.):
            text = (report.write() / "tables.md").read_text(encoding="utf-8")
            cards = report.cards()
        self.assertIn("| DSKD_PPD | 1 |", text)
        self.assertIn("- PPD minus DSKDv2: 0.00 ± 0.00", text)
        self.assertEqual(set(cards), set(hub.TITLES))
        self.assertIn("base_model: facebook/opt-2.7b", cards["opt_2.7b"])


class FakeHub:
    """Takes uploads as the Hub does, with the real rule for ignored files."""
    online = True

    def __init__(self):
        FakeHub.files, FakeHub.private = {}, {}

    def whoami(self):
        return {"name": "someone"}

    def create_repo(self, repo, private, exist_ok):
        self.private[repo] = private

    def upload_folder(self, repo_id, folder_path, path_in_repo, commit_message, ignore_patterns=None):
        from huggingface_hub.utils import filter_repo_objects
        if not self.online:
            raise ConnectionError("no network")
        names = [p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*") if p.is_file()]
        for name in filter_repo_objects(names, ignore_patterns=ignore_patterns):
            self.files.setdefault(repo_id, set()).add(f"{path_in_repo}/{name}")

    def upload_file(self, repo_id, path_or_fileobj, path_in_repo, commit_message):
        self.files.setdefault(repo_id, set()).add(path_in_repo)


class UploadTests(unittest.TestCase):
    RUNS = ("opt_2.7b/tune_lr/lora_s10", "opt_2.7b/final/ppd_s10", "gpt2_340m/ablation/k1_s10", "gpt2_340m/ablation/ppd_s10")

    def setUp(self):
        SchedulerTests.setUp(self)
        for name in self.RUNS:
            folder = scheduler.RUNS / name
            (folder / "best").mkdir(parents=True)
            (folder / "epoch1_step2_loss3.0_rougel4.0").mkdir()
            for file in ("steps.jsonl", "train.log", "state.pt", "best/model.safetensors", "best/config.json",
                         "epoch1_step2_loss3.0_rougel4.0/adapter_model.bin"):
                (folder / file).write_text("x")
            (folder / "result.json").write_text(json.dumps(SchedulerTests.result(self, name, {})))
        for patcher in (patch("huggingface_hub.HfApi", FakeHub), patch.dict(os.environ), patch("builtins.print"), patch.object(hub.time, "sleep")):
            patcher.start()
            self.addCleanup(patcher.stop)
        for key in [k for k in os.environ if k.startswith("HF_")]:
            del os.environ[key]

    broken, dev = {}, {}

    def send(self, **options):
        sender = hub.Uploader(**options)
        for name in hub.pending():
            sender.add(name)
        return sender.finish()

    def weights(self):
        return {f"{repo.split('-', 1)[1]}/{f}" for repo, files in FakeHub.files.items() for f in files if f.endswith(".safetensors")}

    def test_all_files_but_private_ones(self):
        self.assertEqual(self.send(), [])
        self.assertEqual(set(FakeHub.files), {"someone/PPD-OPT-2.7B", "someone/PPD-GPT2-340M", "someone/PPD-analysis"})
        self.assertTrue(all(FakeHub.private.values()))
        files = FakeHub.files["someone/PPD-OPT-2.7B"]
        self.assertEqual({f for f in files if f.startswith("final/")}, {f"final/ppd_s10/{f}" for f in (
            "steps.jsonl", "train.log", "result.json", "best/model.safetensors", "best/config.json")})
        self.assertIn("README.md", files)
        self.assertLessEqual({"tables/tables.md", "tables/runs.csv"}, FakeHub.files["someone/PPD-analysis"])
        self.assertEqual(list(hub.pending()), [])

    def test_choice_of_weights(self):
        self.send(weights="final")
        self.assertEqual(len(self.weights()), 3)
        self.assertFalse([f for f in self.weights() if "tune" in f])
        self.assertIn("tune_lr/lora_s10/steps.jsonl", FakeHub.files["someone/PPD-OPT-2.7B"])
        for name in self.RUNS:
            hub.reset_marker(name)
        self.send(weights="none")
        self.assertEqual(self.weights(), set())

    def test_only_sent_and_unused_weights_are_deleted(self):
        local = lambda: {name for name in self.RUNS if (scheduler.RUNS / name / "best/model.safetensors").exists()}
        self.send(weights="final", free_disk=True)
        self.assertEqual(local(), set(self.RUNS) - {"gpt2_340m/ablation/k1_s10"})
        for name in self.RUNS:
            hub.reset_marker(name)
        self.send(free_disk=True)
        self.assertEqual(local(), {"opt_2.7b/final/ppd_s10", "gpt2_340m/ablation/ppd_s10"})

    def test_failed_uploads_are_tried_again(self):
        with patch.object(FakeHub, "online", False):
            self.assertEqual(self.send(free_disk=True), sorted(self.RUNS))
        self.assertEqual(sorted(hub.pending()), sorted(self.RUNS))
        self.assertTrue(all((scheduler.RUNS / name / "best/model.safetensors").exists() for name in self.RUNS))
        self.assertEqual(self.send(), [])


@unittest.skipIf(os.name == "nt", "the script needs a POSIX shell")
class CudaHomeTests(unittest.TestCase):
    def version(self, **environment):
        """What DeepSpeed asks, and the folder that it asks."""
        code = "import cuda_home, os, subprocess; home = os.environ.get('CUDA_HOME', ''); " \
               "print(home, subprocess.check_output([home + '/bin/nvcc', '-V'], text=True).split('release ')[1][:4])"
        return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                              env={"PYTHONPATH": str(original.ROOT / "trainer"), **environment}).stdout.split()

    def test_only_a_machine_without_nvcc_gets_the_script(self):
        own = str(original.ROOT / "trainer/cuda")
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.version(PATH="/bin", CUDA_HOME=folder), [own, "12.4"])
            compiler = Path(folder) / "bin/nvcc"
            compiler.parent.mkdir()
            compiler.write_text("#!/bin/sh\necho 'Cuda compilation tools, release 11.8, V11.8.89'\n")
            compiler.chmod(0o755)
            self.assertEqual(self.version(PATH="/bin", CUDA_HOME=folder), [folder, "11.8"])


class CommandTests(unittest.TestCase):
    def test_command_lines(self):
        """Every entry of Table 3 gives arguments that its script accepts."""
        for label, (entry, options) in {**original.variants(), **original.variants(per_batch=True)}.items():
            cfg = {"entry": entry, "options": options, "seed": 20}
            line = original.command(cfg, Path("runs/x"))
            with self.subTest(label=label):
                value = lambda key: line[line.index(f"--{key}") + 1]
                self.assertEqual((value("seed"), value("save-dir"), value("peft-lora-r")), ("20", "runs/x", "256"))
                alignment = value("alignment") if "--alignment" in line else "impact"
                self.assertEqual(alignment, "ppd" if "_PPD" in label else "impact")
                self.assertEqual("--alignment-per-batch" in line, label.endswith("_perbatch"))
                self.assertIn("--batched-dev-eval", line)
                self.assertNotIn("--gradient-checkpointing", line)
                self.assertEqual(int(value("batch-size")) * int(value("gradient-accumulation-steps")),
                                 16 if label == "DSKD" or entry.startswith("ResidualKD") else 8)
                self.assertFalse([x for x in line if "/tmp" in x])

    def test_history(self):
        output = ("saved to a/epoch2_step20_loss1.5000_rougel24.5000\nsaved to a/epoch1_step10_loss2.0000_rougel20.0000\n"
                  "saved to a/epoch2_step20_loss1.5000_rougel24.5000")
        self.assertEqual([(r["epoch"], r["dev_dolly"]) for r in original.history(output)], [(1, 20.), (2, 24.5)])


if __name__ == "__main__":
    unittest.main()
