"""Generate predictions for a whole split and score them."""

import torch

from ..data import TokenizedSplit, decode
from .metrics import METRICS


@torch.no_grad()
def predict_split(model, generator, split: TokenizedSplit, batch_size: int, device) -> list[str]:
    preds = []
    for images in split.images.split(batch_size):
        ids = generator.generate(model, images.to(device).float().div_(255.0))
        preds += [decode(row) for row in ids.cpu().tolist()]
    return preds


def evaluate_split(model, generator, split: TokenizedSplit, metric_names, batch_size, device):
    preds = predict_split(model, generator, split, batch_size, device)
    metrics = [METRICS.build(n) for n in metric_names]
    for m in metrics:
        m.update(preds, split.words)
    results = {k: v for m in metrics for k, v in m.compute().items()}
    errors = [(t, p) for t, p in zip(split.words, preds) if t != p]
    return results, errors
