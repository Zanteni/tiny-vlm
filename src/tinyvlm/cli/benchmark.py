"""tinyvlm-bench: CPU vs GPU; train step, naive vs cached generation, data pipelines.

    tinyvlm-bench --config configs/kaggle/baseline.yaml --checkpoint .../best.pt \
        --devices cpu cuda --batch-sizes 1 32 256 --loggers console wandb
"""

import argparse

from ..benchmark import COLUMNS, build_reference_model, run_benchmark
from ..config import config_dict, load_config
from ..data import BATCH_SOURCES, TokenizedSplit
from ..inference import GENERATORS
from ..training.loggers import build_logger


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tinyvlm-bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None, help="trained weights (realistic generation lengths)")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32, 256])
    parser.add_argument("--generators", nargs="+", default=GENERATORS.names())
    parser.add_argument("--data-pipelines", nargs="+", default=BATCH_SOURCES.names())
    parser.add_argument("--mixed-precision", default="no", choices=["no", "fp16", "bf16"])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--split", default="val")
    parser.add_argument("--loggers", nargs="+", default=["console"])
    args = parser.parse_args(argv)

    model_cfg, train_cfg = load_config(args.config)
    split = TokenizedSplit.load(args.data_root or train_cfg.data_root, args.split, model_cfg.max_text_len)
    logger = build_logger(
        args.loggers,
        run_name=f"bench-{train_cfg.run_name}",
        project=train_cfg.wandb_project,
        entity=train_cfg.wandb_entity,
        job_type="benchmark",
        tags=["benchmark"],
        config={**config_dict(model_cfg, train_cfg), "bench": vars(args)},
    )
    rows = run_benchmark(
        model_cfg,
        split,
        build_reference_model(model_cfg, args.checkpoint),
        args.devices,
        args.batch_sizes,
        args.generators,
        args.data_pipelines,
        args.mixed_precision,
        args.warmup,
        args.iters,
    )
    logger.log_table("benchmark", COLUMNS, rows, step=0)
    logger.close()


if __name__ == "__main__":
    main()
