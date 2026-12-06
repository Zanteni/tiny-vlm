"""
Evaluation: generate on full splits, score with pluggable Metrics, log to
console + W&B.

    python -m src.evaluate --checkpoint checkpoints/baseline/best.pt \
        --splits test test_heldout --generator cached --loggers console wandb

Parser: greedy longest-match per grammar slot with an edit-distance
fallback, so "largeredcirle" still parses as large/red/circle. Known
limitation: a typo that changes a segment's LENGTH can shift where the
next segment starts (boundary drift) -- acceptable for scoring
nearly-right output, not adversarial text.
"""
import argparse
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import Optional

import torch

from .data import TokenizedSplit
from .inference import GENERATORS
from .registry import Registry
from .tokenizer import decode
from .training.checkpoint import load_model
from .training.loggers import build_logger

SIZES = ["small", "large"]
COLORS = ["red", "green", "blue", "yellow"]
SHAPES = ["circle", "square", "triangle", "cross"]
RELATIONS = ["leftof", "rightof", "above", "below"]

METRICS: Registry[type["Metric"]] = Registry("metric")


# ------------------------------------------------------------------ parser
def _edit_distance(a: str, b: str) -> int:
    """Levenshtein, O(len(a)*len(b)); words here are <= 8 letters."""
    a, b = sorted((a, b), key=len, reverse=True)   # stable: equal lengths keep (a, b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def _consume_one(word: str, pos: int, vocab: list[str], max_dist: int = 2) -> tuple[Optional[str], int]:
    """Exact prefix match (longest first), else closest within max_dist edits."""
    by_len = sorted(vocab, key=len, reverse=True)
    exact = next((w for w in by_len if word.startswith(w, pos)), None)
    if exact is not None:
        return exact, pos + len(exact)
    fuzzy = next((w for w in by_len
                  if len(word) - pos >= len(w) - max_dist
                  and _edit_distance(word[pos:pos + len(w)], w) <= max_dist), None)
    if fuzzy is not None:
        return fuzzy, min(pos + len(fuzzy), len(word))
    return None, pos


@dataclass
class ParsedWord:
    size1: Optional[str] = None
    color1: Optional[str] = None
    shape1: Optional[str] = None
    relation: Optional[str] = None
    size2: Optional[str] = None
    color2: Optional[str] = None
    shape2: Optional[str] = None

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


# Grammar: size color shape [relation size color shape], as data, not code.
GRAMMAR = [("size1", SIZES), ("color1", COLORS), ("shape1", SHAPES),
           ("relation", RELATIONS), ("size2", SIZES), ("color2", COLORS), ("shape2", SHAPES)]
ATTRIBUTES = [f.name for f in fields(ParsedWord)]


def parse_word(word: str) -> ParsedWord:
    """Fill slots left to right; stop at the end of the text or at the first
    slot nothing plausibly matches (broken output -> missing attributes,
    never a crash or a silent guess)."""
    word, pos, result = word.strip().lower(), 0, ParsedWord()
    for name, vocab in GRAMMAR:
        if pos >= len(word):
            break
        value, pos = _consume_one(word, pos, vocab)
        if value is None:
            break
        setattr(result, name, value)
    return result


# ----------------------------------------------------------------- metrics
class Metric(ABC):
    @abstractmethod
    def update(self, preds: list[str], targets: list[str]): ...

    @abstractmethod
    def compute(self) -> dict: ...


@METRICS.register("exact_match")
class ExactMatch(Metric):
    def __init__(self):
        self.correct = self.total = 0

    def update(self, preds, targets):
        self.correct += sum(p == t for p, t in zip(preds, targets))
        self.total += len(targets)

    def compute(self):
        return {"exact_match": self.correct / max(self.total, 1)}


@METRICS.register("cer")
class CharacterErrorRate(Metric):
    """Total edit distance / total target characters."""
    def __init__(self):
        self.edits = self.chars = 0

    def update(self, preds, targets):
        self.edits += sum(_edit_distance(p, t) for p, t in zip(preds, targets))
        self.chars += sum(len(t) for t in targets)

    def compute(self):
        return {"cer": self.edits / max(self.chars, 1)}


@METRICS.register("per_attribute")
class PerAttributeAccuracy(Metric):
    """Per slot: correct / #targets that HAVE the slot (1-object scenes don't
    count against relation/size2/...)."""
    def __init__(self):
        self.correct = dict.fromkeys(ATTRIBUTES, 0)
        self.total = dict.fromkeys(ATTRIBUTES, 0)

    def update(self, preds, targets):
        for pred, target in zip(preds, targets):
            p, t = parse_word(pred).as_dict(), parse_word(target).as_dict()
            for k, v in t.items():
                self.total[k] += 1
                self.correct[k] += p.get(k) == v

    def compute(self):
        return {f"attr/{k}": self.correct[k] / self.total[k] for k in ATTRIBUTES if self.total[k]}


@METRICS.register("length_accuracy")
class LengthAccuracy(Metric):
    """Did the model stop (<eos>) at the right place? Separates 'wrong
    letters' from 'wrong stopping'."""
    def __init__(self):
        self.correct = self.total = 0

    def update(self, preds, targets):
        self.correct += sum(len(p) == len(t) for p, t in zip(preds, targets))
        self.total += len(targets)

    def compute(self):
        return {"length_accuracy": self.correct / max(self.total, 1)}


def per_attribute_accuracy(preds: list[str], targets: list[str]) -> dict:
    m = PerAttributeAccuracy()
    m.update(preds, targets)
    return {k: m.correct[k] / m.total[k] if m.total[k] else None for k in ATTRIBUTES}


def exact_match(pred: str, target: str) -> bool:
    return pred.strip().lower() == target.strip().lower()


# ------------------------------------------------------------------ runner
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


def main():
    parser = argparse.ArgumentParser(description="Evaluate a TinyVLM checkpoint")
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
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, model_cfg, train_cfg = load_model(args.checkpoint, args.config, device)
    data_root = args.data_root or train_cfg.data_root
    generator = GENERATORS.build(args.generator, model_cfg.max_text_len)

    logger = build_logger(args.loggers, run_name=args.run_name or f"eval-{train_cfg.run_name}",
                          project=train_cfg.wandb_project, entity=train_cfg.wandb_entity,
                          job_type="eval", tags=["eval", *train_cfg.wandb_tags],
                          config={"checkpoint": args.checkpoint, "generator": args.generator,
                                  "model": model_cfg.__dict__})
    summary = {}
    for split_name in args.splits:
        split = TokenizedSplit.load(data_root, split_name, model_cfg.max_text_len)
        results, errors = evaluate_split(model, generator, split, args.metrics, args.batch_size, device)
        summary.update({f"{split_name}/{k}": v for k, v in results.items()})
        logger.log_table(f"{split_name}/errors", ["target", "prediction"], errors[:args.n_errors], step=0)
    logger.log_summary(summary)
    logger.close()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
