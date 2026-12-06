"""CLI: load a checkpoint, describe one or more 64x64 RGB images.

tinyvlm-generate --checkpoint checkpoints/baseline/best.pt --image a.png b.png
"""

import argparse

import torch
from torchvision.io import ImageReadMode, read_image

from ..data import decode
from ..inference import GENERATORS
from ..training.checkpoint import load_model


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tinyvlm-generate")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=None, help="defaults to the .yaml beside the checkpoint")
    parser.add_argument("--image", nargs="+", required=True)
    parser.add_argument("--generator", default="cached", choices=GENERATORS.names())
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg, _ = load_model(args.checkpoint, args.config, device)
    images = torch.stack([read_image(p, ImageReadMode.RGB) for p in args.image]).to(device).float() / 255.0
    ids = GENERATORS.build(args.generator, model_cfg.max_text_len).generate(model, images)
    for path, row in zip(args.image, ids.cpu().tolist()):
        print(f"{path}: {decode(row)}")


if __name__ == "__main__":
    main()
