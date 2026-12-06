"""tinyvlm-train: train from a YAML config.

tinyvlm-train configs/kaggle/baseline.yaml
tinyvlm-train configs/kaggle/blind.yaml train.seed=1 train.lr=1e-3
accelerate launch --multi_gpu --num_processes 2 -m tinyvlm.cli.train configs/kaggle/baseline.yaml
"""

import argparse

from ..config import parse_overrides
from ..training.factory import train


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="tinyvlm-train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", help="YAML config (may `extends:` another)")
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. train.lr=1e-3")
    args = parser.parse_args(argv)
    train(args.config, parse_overrides(args.overrides))


if __name__ == "__main__":
    main()
