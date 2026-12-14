# coding=utf-8
# Copyright 2020 The OpenBMB team. Licensed under the Apache License, Version 2.0.

import argparse
import os
import numpy as np
from distiller import Distiller


def add_model_args(parser: argparse.ArgumentParser):
    """Model arguments"""

    group = parser.add_argument_group('model', 'model configuration')
    group.add_argument('--model-path', type=str, help='model path')
    group.add_argument("--ckpt-name", type=str)
    group.add_argument("--model-type", type=str, default="gpt2")
    group.add_argument("--teacher-model-type", type=str, default=None)
    group.add_argument("--n-gpu", type=int, default=1)
    group.add_argument("--n-nodes", type=int, default=1)
    group.add_argument("--teacher-model-path", type=str)
    group.add_argument("--teacher-model-fp16", action="store_true")
    group.add_argument("--model-parallel", action="store_true")
    group.add_argument("--model-parallel-size", type=int, default=None)
    group.add_argument("--no-value", action="store_true")
    group.add_argument("--dropout-path-rate", type=float, default=None)
    group.add_argument("--fp32", action="store_true")
    group.add_argument("--model-dtype", type=str, default="fp16")
    return parser


def add_runtime_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('runtime', 'runtime configurations')

    group.add_argument("--task", type=str, default=None)
    group.add_argument("--do-train", action="store_true")
    group.add_argument("--do-valid", action="store_true")
    group.add_argument("--do-eval", action="store_true")
    group.add_argument("--skip-test-during-training", action="store_true",
                       help="Use only dev for checkpoint and hyperparameter selection")
    group.add_argument('--base-path', type=str, default=None, help='Path to the project base directory.')
    group.add_argument('--load', type=str, default=None,
                       help='Path to a directory containing a model checkpoint.')
    group.add_argument('--save-dir', type=str, default=None,
                       help='Output directory to save checkpoints to.')
    group.add_argument("--log-interval", type=int, default=10)
    group.add_argument('--save-interval', type=int, default=1000,
                       help='number of iterations between saves')
    group.add_argument("--eval-interval", type=int, default=1000)
    group.add_argument('--local_rank', type=int, default=None,
                       help='local rank passed from distributed launcher')
    group.add_argument("--save-additional-suffix", type=str, default="")
    group.add_argument("--save-rollout", action="store_true")
    group.add_argument("--eb-sample-times", type=int, default=3)
    group.add_argument("--keep-best-n-checkpoints", type=int, default=3)
    group.add_argument("--criterion", type=str, default="cross_entropy")
    group.add_argument("--eval-tqdm", action="store_true")
    group.add_argument("--report-logits", action="store_true")
    group.add_argument("--only-save-projector", action="store_true")
    group.add_argument("--debug", action="store_true")
    group.add_argument("--on-policy", action="store_true")
    group.add_argument("--on-policy-after-n-epochs", type=int, default=3)
    group.add_argument("--stu-gen-ratio", type=float, default=0.5)
    return parser


def add_data_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('data', 'data configurations')
    group.add_argument("--data-dir", type=str, default=None)
    group.add_argument("--processed-data-dir", type=str, default=None)
    group.add_argument("--force-process", action="store_true")
    group.add_argument("--force-process-demo", action="store_true")
    group.add_argument("--data-process-workers", type=int, default=-1)
    group.add_argument("--train-num", type=int, default=-1)
    group.add_argument("--train-ratio", type=float, default=1)
    group.add_argument("--dev-num", type=int, default=-1)
    group.add_argument("--dev-ratio", type=float, default=1)
    group.add_argument("--gen-num", type=int, default=-1)
    group.add_argument("--data-names", type=str, default=None)
    group.add_argument("--prompt-type", type=str, default=None)
    group.add_argument("--num-workers", type=int, default=1)
    group.add_argument("--max-prompt-length", type=int, default=512)
    group.add_argument("--min-prompt-length", type=int, default=128)
    group.add_argument("--json-data", action="store_true")
    group.add_argument("--bin-data", action="store_true")
    group.add_argument("--txt-data", action="store_true")
    
    group.add_argument("--prompt-data-dir", type=str)
    group.add_argument("--pretrain-data-dir", type=str)
    group.add_argument("--eval-ppl", action="store_true")
    group.add_argument("--eval-rw", action="store_true")
    group.add_argument("--eval-gen", action="store_true")
    
    group.add_argument("--only-prompt", action="store_true")
    return parser


def add_hp_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group("hp", "hyper parameter configurations")
    group.add_argument('--batch-size', type=int, default=32,
                       help='Data Loader batch size')
    group.add_argument('--eval-batch-size', type=int, default=32,
                       help='Data Loader batch size')
    group.add_argument('--clip-grad', type=float, default=1.0,
                       help='gradient clipping')
    group.add_argument('--total-iters', type=int, default=None,
                       help='total number of iterations')
    group.add_argument('--train-iters-per-epoch', type=int, default=-1,
                       help='total number of iterations per epoch')
    group.add_argument('--max-length', type=int, default=1024,
                       help='max length of input')
    group.add_argument('--seed', type=int, default=1234,
                       help='random seed for reproducibility')
    group.add_argument("--seed-order", type=int, default=42)
    group.add_argument("--seed-data", type=int, default=42)
    group.add_argument("--seed-ppo", type=int, default=42)
    group.add_argument("--seed-lm", type=int, default=7)
    group.add_argument('--num-epochs', type=int, default=None,
                       help='total number of epochs to train over all training runs')
    group.add_argument('--training-epochs', type=int, default=10000)
    group.add_argument("--gradient-accumulation-steps", type=int, default=1)
    group.add_argument("--gradient-checkpointing", action="store_true")
    group.add_argument("--attn-dtype", default=None)
    
    group.add_argument('--lr', type=float, help='initial learning rate')
    group.add_argument("--lr-min", type=float, default=0.0000001)
    group.add_argument('--weight-decay', type=float, default=1.0e-2,
                       help='weight-decay')
    group.add_argument('--loss-scale', type=float, default=65536,
                       help='loss scale')
    group.add_argument("--kd-rate", type=float, default=0.5)
    group.add_argument("--kd-temperature", type=float, default=1.0)
    group.add_argument("--kd-objective", type=str, default="forward_kl")
    group.add_argument("--teacher-temperature", type=float, default=1.0)
    group.add_argument("--label-smoothing", type=float, default=0.0)
    group.add_argument("--adaptive-kl-alpha", type=float, default=0.5)
    group.add_argument("--skew-lambda", type=float, default=0.1)

    group.add_argument("--ppd-lambda", type=float,
                       help="Alignment weight (default 0.05 with ETA, 0.2 with CE)")
    group.add_argument("--ppd-mode", choices=["paired", "multiscale", "single", "separate"], default="paired",
                       help="Joint cosine, sampled stride 1/2, single spans, or two independent cosines")
    # Share the existing layer selection, calibration and projection settings.
    group.add_argument("--alignment", choices=("impact", "ppd"), default="impact",
                       help="loss that the *_IMPACT criteria add to their baseline, weighted by --impact-lambda")
    group.add_argument("--ppd-calibration", type=int, default=1024,
                       help="training examples used to fit the orthogonal maps of --alignment ppd")
    group.add_argument("--impact-lambda", "--ipact-lambda", dest="impact_lambda", type=float, default=1.0)
    group.add_argument("--impact-top-k", "--ipact-top-k", "--ppd-top-k", dest="impact_top_k", type=int, default=4)
    group.add_argument("--impact-bi-tau", "--ipact-bi-tau", "--ppd-bi-tau", dest="impact_bi_tau", type=float, default=1.0)
    group.add_argument(
        "--impact-bi-calib-samples",
        "--ppd-bi-calib-samples",
        type=int,
        default=256,
        help="Offline BI calibration size (compute once then freeze).",
    )
    group.add_argument(
        "--impact-bi-calib-batch-size",
        "--ppd-bi-calib-batch-size",
        type=int,
        default=1,
        help="Batch size for offline BI teacher forwards during calibration",
    )
    group.add_argument(
        "--impact-bi-calib-offline",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Offline BI calib then freeze (default on). "
             "Use --no-impact-bi-calib-offline to accumulate from train batches.",
    )
    group.add_argument(
        "--impact-bi-online",
        action="store_true",
        help="Legacy: recompute BI/PPL each training batch instead of freezing",
    )
    group.add_argument("--impact-lambda-reg", "--ipact-lambda-reg", "--ppd-ridge", dest="impact_lambda_reg", type=float, default=1.0)
    group.add_argument(
        "--impact-boundary-mode",
        type=str,
        default="linear",
        choices=["linear", "nearest", "containing"],
        help="Teacher boundary state: linear | nearest | containing",
    )
    group.add_argument(
        "--impact-max-overlap",
        type=int,
        default=None,
        help="Restrict |V_overlap| used to fit W_{T->S} (lowest student ids). None = all.",
    )
    group.add_argument(
        "--impact-choose-layer",
        "--choose-layer",
        dest="impact_choose_layer",
        type=str,
        default="BI",
        choices=["BI", "random", "first", "last", "PPL"],
        help="Teacher layer selection for IMPACT when choose_align=BI: BI (default), random, first, last, or PPL",
    )
    group.add_argument(
        "--impact-choose-align",
        "--choose-align",
        dest="impact_choose_align",
        type=str,
        default="BI",
        choices=["BI", "1-1", "1-all", "1-random"],
        help="Layer alignment for IMPACT BPIA (dual_space_kd_v2_impact only for 1-random): "
        "BI, 1-1, 1-all, or 1-random layer alignment",
    )
    group.add_argument(
        "--impact-rail-kd-epochs",
        type=int,
        default=1,
        help="For 1-random: resample teacher layers every N epochs",
    )
    group.add_argument(
        "--impact-rail-kd-iters",
        type=int,
        default=0,
        help="For 1-random: resample every N steps if >0",
    )
    group.add_argument(
        "--impact-rail-kd-no-random",
        action="store_true",
        help="For 1-random: use fixed strided layers instead of random",
    )
    group.add_argument(
        "--impact-rail-kd-show-layers",
        action="store_true",
        help="For 1-random: log resampled layer indices",
    )
    group.add_argument(
        "--impact-rail-kd-has-embed",
        action="store_true",
        help="For 1-random: include teacher embedding layer",
    )
    group.add_argument(
        "--impact-rail-kd-has-final",
        action="store_true",
        help="For 1-random: include teacher final output",
    )

    group.add_argument('--warmup-iters', type=int, default=0,
                       help='percentage of data to warmup on (.01 = 1% of all '
                       'training iters). Default 0.01')
    group.add_argument('--lr-decay-iters', type=int, default=None,
                       help='number of iterations to decay LR over,'
                       ' If None defaults to `--train-iters`*`--num-epochs`')
    group.add_argument('--lr-decay-style', type=str, default='noam',
                       choices=['constant', 'linear', 'cosine', 'exponential', 'noam'],
                       help='learning rate decay function')
    group.add_argument("--scheduler-name", type=str, default="constant_trm")

    return parser


def add_gen_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('generation', 'generation configurations')
    
    group.add_argument("--top-k", type=int, default=0)
    group.add_argument("--top-p", type=float, default=1.0)
    group.add_argument("--do-sample", action="store_true")
    group.add_argument("--no-repeat-ngram-size", type=int, default=6)
    group.add_argument("--repetition-penalty", type=float, default=None)
    group.add_argument("--num-beams", type=int, default=1)
    group.add_argument("--temperature", type=float, default=1)
    group.add_argument("--eval-gen-repeat-times", type=int, default=3)
    group.add_argument("--batched-dev-eval", action="store_true",
                       help="sample all responses for the development set together, see trainer/dev_score.py")
    
    return parser


def add_peft_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('generation', 'generation configurations')
    
    group.add_argument("--peft", type=str, default=None)
    group.add_argument("--peft-lora-r", type=int, default=16)
    group.add_argument("--peft-lora-alpha", type=int, default=64)
    group.add_argument("--peft-lora-dropout", type=float, default=0.1)
    group.add_argument("--peft-name", type=str, default=None)
    group.add_argument("--peft-path", type=str, default=None)
    group.add_argument("--teacher-peft-name", type=str, default=None)
    group.add_argument("--teacher-peft-path", type=str, default=None)
    return parser


def get_args():
    import deepspeed

    parser = argparse.ArgumentParser()
    parser = add_model_args(parser)
    parser = add_runtime_args(parser)
    parser = add_data_args(parser)
    parser = add_hp_args(parser)
    parser = add_gen_args(parser)
    parser = add_peft_args(parser)
    parser = deepspeed.add_config_arguments(parser)
    parser = Distiller.add_distiller_args(parser)
    
    args, unknown = parser.parse_known_args()
    if args.ppd_lambda is None:
        args.ppd_lambda = 0.05 if args.criterion == "dual_space_kd_v2_ppd" else 0.2
    
    assert all(["--" not in x for x in unknown]), unknown
    
    args.local_rank = int(os.getenv("LOCAL_RANK", "0"))
        
    args.n_gpu = args.n_gpu * args.n_nodes
        
    return args
