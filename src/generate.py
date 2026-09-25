"""Thin CLI: load a checkpoint, run generate() on a batch of images, decode."""
import argparse

import torch
from torchvision.io import read_image

from .config import load_config
from .model.builders import build_model
from .tokenizer import decode


def load_model(checkpoint_path, config_path):
    model_cfg, _ = load_config(config_path)
    model = build_model(model_cfg)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--image", required=True, help="path to a 64x64 RGB image")
    parser.add_argument("--max-len", type=int, default=45)
    args = parser.parse_args()

    model = load_model(args.checkpoint, args.config)
    image = read_image(args.image).float().unsqueeze(0) / 255.0  # (1, 3, 64, 64)

    with torch.no_grad():
        ids = model.generate(image, max_len=args.max_len)
    print(decode(ids[0].tolist()))


if __name__ == "__main__":
    main()