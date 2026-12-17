# Paired Prefix Distillation (PPD)

Code for distilling a teacher into a student that uses another tokenizer. It contains PPD, the code of IMPACT and
DSKDv2, the published baselines, and a runner that trains and scores everything below on one server.

| Suite | What it trains | Runs |
|---|---|---:|
| `tinyllama` | Mistral-7B → TinyLLaMA-1.1B: choice of the recipe, then DSKDv2, IMPACT, PPD and SFT with three seeds | 27 |
| `opt` | Qwen2.5-7B-Instruct → OPT-2.7B: the same steps | 26 |
| `ablation` | Qwen1.5-1.8B → GPT2-340M: 62 settings with one seed | 62 |
| `analysis` | Scores of teachers and published students, alignment on held-out text, BERTScore, an LLM judge | 23 |
| `table3` | Qwen2.5-7B-Instruct → GPT2-1.5B: six baselines alone, with IMPACT and with PPD, with the settings of the IMPACT scripts | 23 |
| `published` | DSKDv2, IMPACT and PPD with the hyperparameters of the IMPACT scripts, three pairs, three seeds | 27 |
| `table3_perbatch` | IMPACT and PPD at their full weight in the four baselines of `table3` that scale them down, see below | 8 |
| `cloud` | GPT2-1.5B and OPT-2.7B before training: the cosine of every held-out response under both maps, see below | 2 |

The suites are listed in the order in which they get the GPUs. `table3_perbatch` starts when `table3` is done. A run of
`table3` holds half a GPU for hours, so a suite after it that needs a whole GPU, such as `analysis`, starts when no run
of `table3` waits any more. `python run.py run tinyllama opt ablation analysis published table3 table3_perbatch` gives
those suites priority instead.

## Start

```bash
git clone https://github.com/Thang1703hrsh/PPD.git
cd PPD
cp .env.example .env     # then write HF_TOKEN into .env
tmux new -s ppd
bash run_all.sh
```

`run_all.sh` creates the environment, downloads the models, trains a few steps of every kind of run as a check, and
starts all suites. Arguments are passed on, so `bash run_all.sh tinyllama opt` runs two suites only.

The same steps by hand:

```bash
bash setup.sh                    # creates .venv
source .venv/bin/activate
set -a; . ./.env; set +a         # HF_TOKEN, HF_OWNER, STORE
python run.py prepare            # models, data
python run.py check              # a few steps of every kind of run, and one test upload
python run.py run                # everything
```

`run` can be stopped with Ctrl-C and started again with the same command. Finished runs are kept. The runs of
`published` save their state every five epochs and continue from there. Any other unfinished run starts over.

Look at the progress from another terminal:

```bash
python run.py status             # what is running, finished and failed
python run.py table              # writes and prints the tables of what is finished
tail -f store/runs/tinyllama_1.1b/final/ppd_s10/train.log
```

## What the server needs

* NVIDIA GPUs with a driver that supports CUDA 12.4 (550 or newer). The CUDA toolkit is not needed.
* Python 3.10, 3.11 or 3.12.
* The GPUs are used one run at a time, except in `table3` and `table3_perbatch`, where two runs share a GPU.
  `--per-gpu` changes that number.
* 128 GB of RAM or more. One H200 with three runs of Table 3 worked with 64 GB in our tests.
* Disk: about 120 GB for the models (72 GB for training, 48 GB for the judge and RoBERTa of `analysis`) and up to
  400 GB for trained students. Set `STORE` in `.env` to a folder with enough space. `--free-disk` deletes the local
  weights of tuning and ablation runs after their upload, which saves about half of it.
* Access to huggingface.co. All models are public and pinned to one revision in `runner/models.py`.

## How long it takes

These times come from short runs on one H200 (GPT2-340M: on an H100), multiplied out to whole runs.

| Run | Time per run |
|---|---|
| GPT2-340M, own recipe (`ablation`) | about 4 min |
| TinyLLaMA-1.1B, own recipe | about 7 min |
| OPT-2.7B, own recipe | about 12 min |
| TinyLLaMA-1.1B and OPT-2.7B, recipe of the IMPACT scripts (`published`) | about 32 and 42 min |
| Table 3 with two runs per GPU: ALM, SRA, E-SCOT | 4 to 5 h |
| Table 3: DSKD, ResidualKD | 6 to 8 h |
| Table 3: DSKDv2 | about 15 h, as its trainer samples student responses for half of the batches |

All suites together need about 125 GPU hours, so about 2.5 days on two H200. `table3` takes about 70 of them and
`table3_perbatch` about 23. A run of Table 3 scores Dolly dev after each of its 15 epochs, which takes one to two
minutes.

## Hugging Face Hub

Every finished run is sent in the background. These variables are read from the environment:

| Variable | Meaning | Default |
|---|---|---|
| `HF_TOKEN` | token with write access | the login of `huggingface-cli` |
| `HF_OWNER` | user or organization that gets the repositories | owner of the token |
| `HF_PRIVATE` | `1` private, `0` public | `1` |
| `HF_WEIGHTS` | `all`, `final` (no weights of tuning runs) or `none` | `all` |
| `HF_PREFIX` | first part of the repository names | `PPD` |
| `HF_UPLOAD` | `0` turns uploads off | `1` |

The repositories are `PPD-TinyLLaMA-1.1B`, `PPD-OPT-2.7B`, `PPD-GPT2-340M`, `PPD-GPT2-1.5B` and `PPD-analysis`, with
one folder per run. A free account has 100 GB of private storage, which is less than all weights together. Use an
organization or account with more space, `HF_PRIVATE=0`, or `HF_WEIGHTS=final`.

An upload that fails never stops the training. The reason is in `store/hub/errors.log`, and `python run.py push` sends
what is missing.

## Where things are

Everything that is produced is in `store/` (or in `STORE`).

| Path | Content |
|---|---|
| `runs/<pair>/<stage>/<setting>_s<seed>/` | one run |
| `… /steps.jsonl` | every loss term of every step, see below |
| `… /history.json` | means of each epoch, with the development scores where they are measured |
| `… /result.json` | settings, scores on every test set and generation seed, time and memory. The run is finished when it exists |
| `… /responses/` | generated texts of the test sets |
| `… /best/` | model and tokenizer, for `from_pretrained` |
| `… /train.log`, `error.txt` | output of the process, and the error of a failed run |
| `reports/<suite>.json` | scores of each stage, and so the reason for each choice of the recipe |
| `tables/runs.csv` | one row per run |
| `tables/tables.md` | means and standard deviations over the training seeds, PPD minus each method per seed, and the scores that the IMPACT paper reports for the same pair |
| `state.json` | what `run.py status` prints |
| `cache/` | the judge and RoBERTa of `analysis`, which are downloaded when it starts. `HF_HOME` or `HF_HUB_CACHE` put them elsewhere |

One line of `steps.jsonl` has these values. The terms are stored before their weights, and `loss` contains the weights.

| Name | Meaning |
|---|---|
| `loss` | the loss that is trained |
| `ce` | cross-entropy on the reference response. It is logged for every method, also when the KD rate is 1 and it is not trained |
| `t2s`, `s2t` | divergence in the student's and in the teacher's output space |
| `t2s_ce` | cross-entropy that trains the projector of the teacher states |
| `agree` | share of aligned tokens on which the projected teacher predicts the teacher's own token |
| `aux` | alignment loss of PPD or IMPACT |
| `gnorm`, `lr`, `tokens`, `step`, `epoch` | gradient norm before clipping, learning rate, response tokens of the batch |

The original trainers of `table3` use their own names and write the mean of every ten steps: `loss`, `nll_loss`
(cross-entropy), `kd_loss`, `impact_loss` (the alignment loss of IMPACT or PPD), the terms of each baseline, `lr`,
`step_time` and `micro_step_time`. As in their loss, every value is divided by the mean number of response tokens of a
micro-batch. Their development scores are in `result.json` under `history`.

## Options

```bash
python run.py run tinyllama opt              # named suites, the first has priority
python run.py run --gpus 0                   # one GPU
python run.py run --per-gpu 3                # three runs of Table 3 on each GPU
python run.py run table3 table3_perbatch --table3-seeds 10 20 30
python run.py run --seeds 10 20 30 40 50     # more training seeds of tinyllama, opt and published
python run.py run ablation --ablation-seeds 10 20 30   # the ablation with three seeds
python run.py run --weights final --free-disk
python run.py run --no-upload                # send later with `python run.py push`
```

Adding seeds or suites later keeps every finished run. Only one `run.py run` may use a store at a time, so use
`--gpus` and another `STORE` to split the work.

## What each suite does

### Choices and scores

Every choice uses four development sets: Dolly dev, and parts of Super-NaturalInstructions,
UnnaturalInstructions and DialogSum that do not overlap with the test sets. Test scores are ROUGE-L on Dolly, S-NI,
SelfInst, DialogSum and Vicuna with generation seeds 10 to 50.

### `tinyllama` and `opt`

These have four stages. The first three use one seed and never touch the test sets.

1. `tune_lr`: learning rates for DSKDv2, and LoRA with rank 256.
2. `tune_recipe`: how teacher tokens without a counterpart are labelled, a KD rate of 0.5, two more epochs. A change
   is kept when it gains more than 0.2 points.
3. `tune_weight`: three weights for PPD and three for IMPACT, so both get the same number of trials.
4. `final`: DSKDv2, IMPACT, PPD and SFT with three seeds and the chosen recipe.

### `ablation`

It changes one thing at a time from the final recipe of GPT2-340M, with training seed 10. The groups are listed in
`ablation_settings()` in `runner/suites.py`: parts of the paired loss, the map between the two spaces, prompt or
response positions, the weight, number and choice of layers, the temperature, the divergence, the recipe and the amount
of training data.

### `table3`

It runs the trainers and criteria in `baselines/` and `DSKDv2/` with the options of
`baselines/scripts/gptxl/*.sh`, which are copied into `runner/table3.json`. These scripts are the source of the
settings, because the paper leaves them to its appendix. For each baseline there are up to four runs:

| Name | Setting |
|---|---|
| `ALM` | script of the baseline |
| `ALM_matched` | baseline with the KD rate, temperature and batch of its IMPACT script. It exists only where the two scripts differ |
| `ALM_IMPACT` | script of the baseline with IMPACT |
| `ALM_PPD` | the IMPACT script with `--alignment ppd`, so the weight and the number of layers are those of IMPACT |

IMPACT's gain is the difference between `_IMPACT` and `_matched`. The difference to the plain baseline also contains the
change of the other options. Four things differ from the scripts, and none of them changes the loss:

* each run uses one GPU and, where the script used two, twice the gradient accumulation;
* the teacher is loaded with its adapter merged;
* gradient checkpointing is off;
* after each epoch the three responses per prompt of Dolly dev are sampled together, with the decoding and the metric
  of the trainers (`trainer/dev_score.py`). The trainers call `generate` of transformers three times instead, which
  took about two hours per run in our tests.

The default is one training seed, as each run takes hours.

ALM weights its terms by the inverse norm of their gradients at the last layer of the student. In a test of 60 steps
its cross-entropy term got a weight near 0 (`gradmag_weight_sft` in `steps.jsonl`), and the development score of
`ALM_IMPACT` stayed near that of the initial student, while the other baselines rose from about 8 to about 21. The IMPACT
paper reports an average test ROUGE-L of 17.4 for ALM after 15 epochs. If ALM ends far below that, this weighting is
the place to look.

### IMPACT's weight in `table3`, and `table3_perbatch`

Look at the criteria of DSKD, SRA, E-SCOT and ResidualKD with IMPACT in `baselines/code/criterions/*_IMPACT.py`. The
terms of the baseline are sums over tokens. The criterion divides the whole loss by the mean number of response tokens
of a micro-batch, about 400 here. The alignment loss is a mean, so it is divided as well, and its effective weight is λ
divided by that number. In the check runs `impact_loss` is 0.0024 for an alignment loss near 1. `table3` keeps this, as
it is in the scripts, so `_IMPACT` minus `_matched` measures the published setting. DSKDv2 adds means to means and is
not affected. ALM rescales its terms so that their gradients have the same norm, so a constant factor on one term has
no effect there.

`table3_perbatch` runs the IMPACT scripts of these four baselines again with `--alignment-per-batch`, which multiplies
the alignment loss by the number of tokens before the division. IMPACT and PPD then have the weight λ, as in DSKDv2.
The runs are called `NAME_IMPACT_perbatch` and `NAME_PPD_perbatch` and appear in the same table as the other runs of
Table 3. The span and geometric terms of SRA are means over examples and are divided in the same way. The option
leaves them as they are.

### `published`

It answers how much of a difference comes from our recipe. It uses the learning rate, epochs, KD rate,
divergence and batch size of the IMPACT scripts, and PPD takes the weight, layers and temperature of IMPACT.

### `analysis`

It starts when the first three suites are done. It scores the teachers, the initial students and students that others
have published. On text that no run has seen, it measures PPD's distance and the similarity of teacher and student. It
compares responses with BERTScore and with Mistral-Small-24B as a judge, which needs 47 GB of downloads.

### `cloud`

It trains nothing and needs no other suite. For GPT2-1.5B and OPT-2.7B before training, it fits the two maps of
`analysis` and measures, for each held-out response of Dolly with a shared boundary, the cosine between the student's
increments and the projected teacher increments in every selected layer. `python run.py run cloud` starts it. The
two results are `store/runs/analysis/cloud/gpt2_1.5b/result.json` and `store/runs/analysis/cloud/opt_2.7b/result.json`,
with the values under `students.initial.vocab.cosine_by_example` and `students.initial.procrustes.cosine_by_example`
(one row per response in `students.initial.examples_used`, one column per layer in `layers`). Each run loads a 7B
teacher and one student on one GPU. It has not been timed.

## The code

| Folder | Content |
|---|---|
| `DSKDv2/code/ppd.py`, `criterions/dual_space_kd_v2_ppd.py` | PPD for the original DSKDv2 trainer |
| `DSKDv2/code/ppd_plugin.py` | PPD as a replacement for the alignment loss in the baselines with IMPACT |
| `trainer/` | a faster trainer for DSKDv2, IMPACT and PPD on one GPU. The frozen teacher runs once and its states are kept. `trainer/cuda/bin/nvcc` is a script that tells DeepSpeed the CUDA version on machines without the toolkit |
| `baselines/` | DSKD, DSKDv2, ALM, SRA, E-SCOT and ResidualKD, alone and with IMPACT. `--alignment ppd` puts PPD in the place of IMPACT, `--alignment-per-batch` gives it its full weight, `--batched-dev-eval` samples the development set in large batches |
| `runner/` | suites, scheduler, uploads and tables |
| `tests/` | equality of the fast trainer and the original criteria (loss, maps and gradients), the scheduler, the command lines of `table3`, the development score of the original trainers, and the analyses for every pair of model families |

`bash tests/run.sh` runs the tests on the CPU. Those for OPT and TinyLLaMA need `python run.py prepare` first.

One run without the runner:

```bash
cd store
PYTHONPATH=../trainer python ../trainer/fast_distill.py --method ppd --student models/gpt2_medium \
  --teacher models/teacher_mcw --data data/dolly --out runs/mine --projection procrustes --weight 1 --layers 4 \
  --objective skewed_reverse_kl --kd_rate 1 --batch 32 --lr 6e-5 --epochs 4 --freeze_embeddings 1 --eval_batch 2000
```

## When something goes wrong

| What happens | What to do |
|---|---|
| A run fails | It is repeated once, and the others go on. `status` names it, and the reason is at the end of its `train.log`. The next `run.py run` tries it again |
| Out of memory in `table3` | Start again with `--per-gpu 1` |
| Out of memory while scoring | Lower `eval_batch` in `runner/suites.py`. Runs whose settings have changed are trained again, and their old folder is renamed to `<name>.old1` |
| `another run.py run uses …` | A scheduler is still active. `status` shows its age, and the lock ends with its process |
| A process dies without `error.txt` | The first lines of its output are in `store/queue/*.log`. The system may have stopped it because the memory of the machine was full, which `dmesg` shows |
