"""What is run: the pairs, the recipes and the stages of every suite.

A suite is a generator. It yields a stage (several named settings, each with one run per training seed),
receives the scores of that stage and yields the next one. Every choice uses the development sets only.
The scores come from the files in `store/runs`, so a suite that is started again repeats its choices and
trains what is missing.
"""
from statistics import mean

from runner import original
from runner.models import PUBLISHED

SEEDS = (10, 20, 30)  # training seeds of every reported number
GENERATION_SEEDS = (10, 20, 30, 40, 50)
MARGIN = .2  # a change of the recipe is kept when it gains more than two runs of one recipe differ by

PAIRS = {
    "gpt2_340m": dict(student="gpt2_medium", teacher="teacher_mcw", layers=4),
    "gpt2_1.5b": dict(student="gpt2_xl", teacher="teacher_7b", layers=4),
    "tinyllama_1.1b": dict(student="tinyllama", student_type="tinyllama", teacher="teacher_mistral",
                           teacher_type="mistral", layers=4),
    "opt_2.7b": dict(student="opt", student_type="opt", teacher="teacher_7b", layers=4),
}
# The recipe that was chosen on the development sets for the GPT-2 students. It has no cross-entropy term.
# `dev_start` beyond the last epoch means that only the last checkpoint is scored.
RECIPE = dict(batch=32, kd_rate=1., objective="skewed_reverse_kl", freeze_embeddings=True, dev_start=99,
              save_every=0, eval_batch=2000)
RECIPES = {
    "gpt2_340m": dict(RECIPE, lr=6e-5, epochs=4),
    "gpt2_1.5b": dict(RECIPE, lr=2e-5, epochs=3),
    "tinyllama_1.1b": dict(RECIPE, lr=2e-5, epochs=3),
    "opt_2.7b": dict(RECIPE, lr=2e-5, epochs=3),
}
# The settings of the DSKDv2 and IMPACT scripts in `baselines/scripts`. The epoch with
# the best development score is kept.
PUBLISHED_RECIPE = dict(batch=8, objective="forward_kl", freeze_embeddings=False, dev_start=1, save_every=5,
                        eval_batch=2000, final_dev_seeds=1, ridge=1.)
PUBLISHED_RECIPES = {
    "gpt2_340m": dict(PUBLISHED_RECIPE, lr=5e-4, epochs=20, kd_rate=.8, tau=1.),
    "tinyllama_1.1b": dict(PUBLISHED_RECIPE, lr=1e-3, epochs=15, kd_rate=.5, tau=2., lora=256),
    "opt_2.7b": dict(PUBLISHED_RECIPE, lr=1e-3, epochs=15, kd_rate=.8, tau=1., lora=256),
}
METHODS = {
    "sft": dict(method="base", kd_rate=0.),  # the same trainer without its teacher
    "base": dict(method="base"),  # DSKDv2 with Exact Token Alignment
    "impact": dict(method="impact", weight=.25),
    "ppd": dict(method="ppd", weight=1., projection="procrustes"),
}


def configure(pair, options):
    """Full options of one training run. Paths are relative to the store."""
    options = dict(options)
    recipe = (PUBLISHED_RECIPES if options.pop("recipe", "") == "published" else RECIPES)[pair]
    cfg = {"kind": "train", **recipe, **PAIRS[pair], **METHODS[options.pop("method")], **options}
    return {**cfg, "student": f"models/{cfg['student']}", "teacher": f"models/{cfg['teacher']}", "data": "data/dolly"}


def stage(pair, name, settings, seeds=SEEDS, together=3, **common):
    """`settings` maps a label to the options that differ from the recipe. At most `together` runs share a
    process, which keeps the teacher and its cached states between runs that need the same ones."""
    runs = {label: {f"{pair}/{name}/{label}_s{seed}": configure(pair, {**common, **options, "seed": seed})
                    for seed in seeds} for label, options in settings.items()}
    return {"name": f"{pair}/{name}", "runs": runs, "settings": settings, "together": together}


def best(rows, labels=None):
    """The label with the highest development score."""
    known = [label for label in labels or rows if "dev" in rows[label]]
    if not known:
        raise RuntimeError("no setting of this stage has finished")
    return max(known, key=lambda label: rows[label]["dev"])


def combine(reference, dev, settings, rows, groups):
    """Add to `reference` the best change of every group that gains more than MARGIN over `dev`."""
    kept = []
    for group in groups:
        if any("dev" in rows[label] for label in group):
            label = best(rows, group)
            if rows[label]["dev"] > dev + MARGIN:
                kept.append(label)
    for label in sorted(kept, key=lambda label: rows[label]["dev"]):
        reference = {**reference, **{k: v for k, v in settings[label].items() if reference.get(k) != v}}
    return reference, kept


def pair_suite(pair, rates, seeds):
    """Choose the recipe with DSKDv2, then the weight of each alignment loss, then train every method."""
    tune = dict(seeds=SEEDS[:1], test=False, final_dev_seeds=2)
    settings = {f"lr{rate:g}": {"lr": rate} for rate in rates}
    settings["lora"] = {"lr": 1e-3, "lora": 256, "epochs": 5}  # the parameterization of the published scripts
    rows = yield stage(pair, "tune_lr", settings, method="base", **tune)
    start = best(rows)
    recipe, dev = settings[start], rows[start]["dev"]

    settings = {
        "unknown_first": {**recipe, "unknown": "first"}, "unknown_drop": {**recipe, "unknown": "drop"},
        "kd_rate0.5": {**recipe, "kd_rate": .5}, "longer": {**recipe, "epochs": recipe.get("epochs", 3) + 2},
    }
    rows = yield stage(pair, "tune_recipe", settings, together=2, method="base", **tune)
    recipe, kept = combine(recipe, dev, settings, rows, [["unknown_first", "unknown_drop"], ["kd_rate0.5"], ["longer"]])
    print(f"{pair}: recipe {start} {' '.join(kept)} {recipe}", flush=True)

    weights = {"ppd": (.3, 1., 3.), "impact": (.25, 1., 4.)}
    settings = {f"{method}{w:g}": {**recipe, "method": method, "weight": w} for method in weights for w in weights[method]}
    rows = yield stage(pair, "tune_weight", settings, **tune)
    chosen = {method: settings[best(rows, [x for x in settings if x.startswith(method)])] for method in weights}
    print(f"{pair}: weights { {m: c['weight'] for m, c in chosen.items()} }", flush=True)

    sft = {k: v for k, v in recipe.items() if k != "kd_rate"}
    yield stage(pair, "final", {"base": {**recipe, "method": "base"}, "ppd": chosen["ppd"], "impact": chosen["impact"],
                                "sft": {**sft, "method": "sft"}}, seeds, final_dev_seeds=2)


def published_suite(pairs, seeds):
    """DSKDv2, IMPACT and PPD with the hyperparameters of the published scripts."""
    for pair in pairs:
        ppd = {"weight": .25}  # the weight, the layers and the temperature of IMPACT, so only the loss differs
        yield stage(pair, "published_recipe", {"base": {"method": "base"}, "impact": {"method": "impact"},
                                               "ppd": {"method": "ppd", **ppd}}, seeds, together=1, recipe="published")


def ablation_settings():
    """Groups of settings for GPT2-340M. One change of the final recipe at a time."""
    ppd, base, impact, sft = ({"method": m} for m in ("ppd", "base", "impact", "sft"))
    train = 11435  # examples in Dolly train
    groups = {
        "reference": {"ppd": ppd, "base": base, "impact": impact, "sft": sft},
        "loss": {  # what the paired distance is made of
            "single": {**ppd, "mode": "single"}, "separate": {**ppd, "mode": "separate"},
            "window4": {**ppd, "window": 4}, "window8": {**ppd, "window": 8}},
        "map": {"map_vocab": {**ppd, "projection": "vocab"}, "map_ridge": {**ppd, "projection": "ridge"},
                "map_random": {**ppd, "projection": "random"},
                "impact_procrustes": {**impact, "projection": "procrustes"}},
        "scope": {"scope_prompt": {**ppd, "scope": "prompt"}, "scope_full": {**ppd, "scope": "full"}},
        "weight": {f"lambda{w:g}": {**ppd, "weight": w} for w in (.1, .3, 3., 10.)},
        "impact_weight": {f"impact_lambda{w:g}": {**impact, "weight": w} for w in (1., 4.)},
        "layers": {f"k{k}": {**ppd, "layers": k} for k in (1, 2, 6, 8, 12)},
        "selection": {f"select_{s}": {**ppd, "select": s} for s in ("BI-uniform", "PPL", "first", "last", "random", "all")},
        "temperature": {f"tau{t:g}": {**ppd, "tau": t} for t in (.5, 1., 5.)},
        "divergence": {f"{name}_{o}": {**method, "objective": o} for name, method in (("ppd", ppd), ("base", base))
                       for o in ("forward_kl", "reverse_kl", "skewed_forward_kl")},
        "recipe": {
            **{f"{name}_kd_rate{r:g}": {**method, "kd_rate": r} for name, method in (("ppd", ppd), ("base", base))
               for r in (.5, .8)},
            **{f"{name}_T{t:g}": {**method, "kd_temperature": t} for name, method in (("ppd", ppd), ("base", base))
               for t in (1., 4.)},
            "ppd_lr3e-5": {**ppd, "lr": 3e-5}, "ppd_lr1.2e-4": {**ppd, "lr": 1.2e-4},
            "ppd_train_embeddings": {**ppd, "freeze_embeddings": False},
            "ppd_epochs2": {**ppd, "epochs": 2}, "ppd_epochs8": {**ppd, "epochs": 8}},
        "data": {f"{name}_data{p}": {**method, "train_limit": round(train * p / 100)}
                 for name, method in (("ppd", ppd), ("base", base), ("impact", impact)) for p in (10, 25, 50)},
    }
    return groups


def ablation_suite(seeds):
    """All settings form one stage, because no later run depends on them."""
    settings = {label: options for group in ablation_settings().values() for label, options in group.items()}
    yield stage("gpt2_340m", "ablation", settings, seeds, final_dev_seeds=1)


def table3_suite(seeds):
    """The published baselines with their own trainers, alone, with IMPACT and with PPD."""
    yield original.pretraining()
    yield original.stage(seeds)


def table3_perbatch_suite(seeds):
    """IMPACT and PPD in the four baselines that divide the alignment loss by the number of tokens, without that."""
    yield original.pretraining()
    yield original.stage(seeds, per_batch=True)


def analysis_suite(seeds):
    """Scores of teachers, initial and published students, then analyses of the stored runs."""
    score = lambda name: {"kind": "evaluate", "model": f"models/{name}", "seeds": list(GENERATION_SEEDS)}
    names = ["teacher_mistral", "teacher_7b", "teacher_mcw", "tinyllama", "opt", "gpt2_medium", *PUBLISHED]
    runs = {name: {f"analysis/models/{name}": score(name)} for name in names}
    yield {"name": "analysis/models", "runs": runs, "settings": {}, "together": 4}

    runs, methods = {}, ("base", "impact", "ppd", "sft")
    pairs = {"tinyllama_1.1b": "final", "opt_2.7b": "final", "gpt2_340m": "ablation"}
    for pair, folder in pairs.items():
        students = {f"{m}_s{s}": f"{pair}/{folder}/{m}_s{s}" for m in methods for s in seeds}
        for kind in ("align", "structure"):
            runs[f"{kind}_{pair}"] = {f"analysis/{kind}/{pair}": {"kind": kind, "pair": pair, "students": students}}
    yield {"name": "analysis/states", "runs": runs, "settings": {}, "together": 1}

    trained = [f"{pair}/{folder}/{m}_s{seeds[0]}" for pair, folder in pairs.items() for m in methods]
    public = [f"analysis/models/{name}" for name in ("teacher_mistral", "teacher_7b", *PUBLISHED)]
    comparisons = {}
    for pair, folder in pairs.items():
        own = f"{pair}/{folder}/ppd_s{seeds[0]}"
        comparisons.update({f"{pair}: ppd against {m}": [own, f"{pair}/{folder}/{m}_s{seeds[0]}"] for m in methods if m != "ppd"})
        comparisons.update({f"{pair}: ppd against {name}": [own, f"analysis/models/{name}"] for name in PUBLISHED
                            if pair.startswith(name.split("_")[0])})
    yield {"name": "analysis/responses", "settings": {}, "together": 1, "runs": {
        "bertscore": {"analysis/bertscore/all": {"kind": "bertscore", "runs": trained + public}},
        "judge": {"analysis/judge/mistral": {"kind": "judge", "comparisons": comparisons}}}}


def cloud_suite():
    """The cosine of every held-out response under the vocabulary map and the orthogonal map, before training."""
    runs = {f"cloud_{pair}": {f"analysis/cloud/{pair}": {"kind": "cloud", "pair": pair}} for pair in ("gpt2_1.5b", "opt_2.7b")}
    yield {"name": "analysis/cloud", "runs": runs, "settings": {}, "together": 1}


def suites(seeds=SEEDS, table3_seeds=SEEDS[:1], ablation_seeds=SEEDS[:1]):
    """name: (generator, suites that have to finish first). The order is the priority on the GPUs.

    The ablation and Table 3 use one training seed unless more are named.
    """
    return {
        "tinyllama": (pair_suite("tinyllama_1.1b", (1e-5, 2e-5, 4e-5, 8e-5), seeds), ()),
        "opt": (pair_suite("opt_2.7b", (1e-5, 2e-5, 4e-5), seeds), ()),
        "ablation": (ablation_suite(ablation_seeds), ()),
        "analysis": (analysis_suite(seeds), ("tinyllama", "opt", "ablation")),
        "table3": (table3_suite(table3_seeds), ()),
        "published": (published_suite(PUBLISHED_RECIPES, seeds), ()),
        "table3_perbatch": (table3_perbatch_suite(table3_seeds), ("table3",)),
        "cloud": (cloud_suite(), ()),
    }


NEEDS = {  # models of every suite
    "tinyllama": ["teacher_mistral", "tinyllama"],
    "opt": ["teacher_7b", "opt"],
    "ablation": ["teacher_mcw", "gpt2_medium"],
    "table3": ["teacher_7b", "gpt2_xl"],
    "table3_perbatch": ["teacher_7b", "gpt2_xl"],
    "published": ["teacher_mcw", "gpt2_medium", "teacher_mistral", "tinyllama", "teacher_7b", "opt"],
    "analysis": ["teacher_mistral", "teacher_7b", "teacher_mcw", "tinyllama", "opt", "gpt2_medium", *PUBLISHED],
    "cloud": ["teacher_7b", "gpt2_xl", "opt"],
}


def scores(results):
    """One row of a stage from the results of its seeds."""
    row = {}
    devs = [(r["dev"]["avg"] if "dev" in r else r.get("best", {}).get("score")) for r in results]
    if results and all(d is not None for d in devs):
        row["dev"] = mean(devs)
    if results and all("test" in r for r in results):
        row["test"] = mean(r["test"]["avg"] for r in results)
    return row
