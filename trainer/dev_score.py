"""Development score of the original trainers, sampled in large batches.

After every epoch they call `generate` of transformers three times over all of Dolly dev. This reads each prompt once
and samples its three responses together. Prompts, decoding (temperature 1, no n-gram rule, 256 new tokens), the
decoded text and the metric are those of the trainers. The random numbers of the training are not touched.
"""
import copy
from pathlib import Path
from statistics import mean

import torch

from fast_eval import MAX_PROMPT, _rouge, generate, load_rows


def dev_score(args, tokenizer, model, repeats, batch=160):
    """Mean ROUGE-L over `repeats` responses per prompt. `batch` leaves room for other runs on the same GPU."""
    if args.max_prompt_length != MAX_PROMPT:
        raise ValueError(f"trainer/fast_eval.py cuts prompts at {MAX_PROMPT} tokens, not at {args.max_prompt_length}")
    prompts, answers = load_rows(Path(args.data_dir) / "dev.jsonl")  # the trainers read every row
    student = copy.deepcopy(model)  # sampling changes modules of the model it gets
    if hasattr(student, "merge_and_unload"):
        student = student.merge_and_unload()
    texts, _ = generate(student, tokenizer, prompts, args.seed, batch, ngram=0, raw=True, copies=repeats,
                        max_new_tokens=args.max_length - args.max_prompt_length)
    del student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # other runs on this GPU may need the memory
    runs = [round(100 * mean(_rouge((texts[i * repeats + k], answer)) for i, answer in enumerate(answers)), 4)
            for k in range(repeats)]
    return {"rougeL": round(mean(runs), 4), "runs": runs}
