"""tinyvlm-eval: generate on full splits, score, log to console/W&B.

tinyvlm-eval --checkpoint checkpoints/baseline/best.pt --splits test test_heldout --loggers console wandb
"""

import argparse
import json

import torch

from ..data import TokenizedSplit
from ..evaluation import METRICS, evaluate_split
from ..inference import GENERATORS
from ..training.checkpoint import load_model
from ..training.loggers import build_logger


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tinyvlm-eval", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None, help="defaults to the .yaml saved beside the checkpoint")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--splits", nargs="+", default=["test", "test_heldout"])
    parser.add_argument("--generator", default="cached", choices=GENERATORS.names())
    parser.add_argument("--metrics", nargs="+", default=METRICS.names(), choices=METRICS.names())
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--loggers", nargs="+", default=["console"])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--n-errors", type=int, default=25, help="misprediction examples to log")
    parser.add_argument("--output", default=None, help="write the summary JSON here")
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg, train_cfg = load_model(args.checkpoint, args.config, device)
    data_root = args.data_root or train_cfg.data_root
    generator = GENERATORS.build(args.generator, model_cfg.max_text_len)

    logger = build_logger(
        args.loggers,
        run_name=args.run_name or f"eval-{train_cfg.run_name}",
        project=train_cfg.wandb_project,
        entity=train_cfg.wandb_entity,
        job_type="eval",
        tags=["eval", *train_cfg.wandb_tags],
        config={"checkpoint": args.checkpoint, "generator": args.generator, "model": model_cfg.__dict__},
    )
    summary = {}
    for split_name in args.splits:
        split = TokenizedSplit.load(data_root, split_name, model_cfg.max_text_len)
        results, errors = evaluate_split(model, generator, split, args.metrics, args.batch_size, device)
        summary.update({f"{split_name}/{k}": v for k, v in results.items()})
        logger.log_table(f"{split_name}/errors", ["target", "prediction"], errors[: args.n_errors], step=0)
    logger.log_summary(summary)
    logger.close()
    text = json.dumps(summary, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
