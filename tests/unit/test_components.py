"""Registries, config inheritance, sampler sharding, schedules, parser, metrics."""

import pytest
import torch

from tests.conftest import REPO_ROOT
from tinyvlm.config import load_config, parse_overrides
from tinyvlm.data import RandomOrder, SequentialOrder, ShardedIndexSampler
from tinyvlm.evaluation import METRICS, parse_word, per_attribute_accuracy
from tinyvlm.registry import Registry
from tinyvlm.training.schedules import LR_SCHEDULES


def test_registry_unknown_name_lists_options():
    reg = Registry("thing")
    reg.register("a")(int)
    with pytest.raises(KeyError, match="available: \\['a'\\]"):
        reg.get("b")


def test_config_extends_and_overrides():
    overrides = parse_overrides(["train.seed=3", "model.n_layers=2"])
    m, t = load_config(str(REPO_ROOT / "configs/kaggle/blind.yaml"), overrides)
    assert m.visual_tokenizer == "blind"  # from kaggle/blind.yaml
    assert t.mixed_precision == "fp16"  # from kaggle/baseline.yaml
    assert m.d_model == 256  # from baseline.yaml
    assert t.seed == 3 and m.n_layers == 2  # CLI overrides


@pytest.mark.parametrize("drop_last", [True, False])
def test_sampler_shards_are_disjoint_and_cover(drop_last):
    n, bs, world = 103, 8, 2
    seen = []
    for rank in range(world):
        s = ShardedIndexSampler(n, bs, RandomOrder(0), drop_last, rank, world)
        batches = list(s)
        assert len(batches) == len(s)
        assert all(len(b) == bs for b in batches) or not drop_last
        seen += torch.cat(batches).tolist()
    assert len(seen) == len(set(seen))  # disjoint across ranks
    assert drop_last or sorted(seen) == list(range(n))


def test_sampler_reshuffles_each_epoch():
    s = ShardedIndexSampler(50, 50, RandomOrder(0), False)
    assert not torch.equal(next(iter(s)), next(iter(s)))
    assert torch.equal(next(iter(ShardedIndexSampler(5, 5, SequentialOrder(), False))), torch.arange(5))


def test_cosine_schedule_shape():
    sched = LR_SCHEDULES.build("cosine", 1000, 100, 0.1)
    assert sched(0) == pytest.approx(0.01)
    assert sched(99) == pytest.approx(1.0)
    assert sched(1000) == pytest.approx(0.1)
    assert all(sched(s) >= sched(s + 1) for s in range(100, 999))


def test_parser_tolerates_typos():
    p = parse_word("largeredcirle")
    assert (p.size1, p.color1, p.shape1) == ("large", "red", "circle")
    p = parse_word("smallbluesquareleftoflargeyellowtriangle")
    assert p.relation == "leftof" and p.shape2 == "triangle"


def test_metrics():
    preds, targets = ["largeredcircle", "smallredcircle"], ["largeredcircle", "largeredcircle"]
    results = {}
    for name in METRICS.names():
        m = METRICS.build(name)
        m.update(preds, targets)
        results.update(m.compute())
    assert results["exact_match"] == 0.5
    assert results["attr/size1"] == 0.5 and results["attr/color1"] == 1.0
    assert results["length_accuracy"] == 1.0
    assert per_attribute_accuracy(preds, targets)["relation"] is None
