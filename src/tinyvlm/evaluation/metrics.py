"""Metrics over (predicted word, target word) pairs: update(...) then compute()."""

from abc import ABC, abstractmethod

from ..registry import Registry
from .parser import ATTRIBUTES, _edit_distance, parse_word

METRICS: Registry[type["Metric"]] = Registry("metric")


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
