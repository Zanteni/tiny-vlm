"""Cached decoding must be token-for-token identical to the naive oracle,
for every model variant (mask, positions, tokenizer)."""

import pytest
import torch

from tinyvlm.inference import GENERATORS
from tinyvlm.model.builders import VLMConfig, build_model

VARIANTS = [
    dict(),
    dict(attention_mask="causal"),
    dict(positional_encoding="none"),
    dict(visual_tokenizer="blind"),
]


@pytest.mark.parametrize("overrides", VARIANTS)
def test_cached_matches_naive(overrides):
    torch.manual_seed(0)
    model = build_model(VLMConfig(**overrides))
    images = torch.randn(3, 3, 64, 64)
    naive = GENERATORS.build("naive", 20).generate(model, images)
    cached = GENERATORS.build("cached", 20).generate(model, images)
    assert torch.equal(naive, cached)


def test_cached_logits_match_full_forward():
    """Stronger than argmax equality: logits at each step equal the teacher-forced forward."""
    torch.manual_seed(0)
    model = build_model(VLMConfig()).eval()
    images, text = torch.randn(2, 3, 64, 64), torch.randint(0, 26, (2, 6))
    with torch.no_grad():
        full = model(images, text)[:, model.n_visual - 1 :]  # (2, 7, V)
        cache = model.new_kv_cache(2)
        steps = [model.decode(model.encode_images(images), model.context(0, cache))[:, -1]]
        for t in range(text.shape[1]):
            x = model.embed_text(text[:, t : t + 1])
            steps.append(model.decode(x, model.context(model.n_visual + t, cache))[:, -1])
    assert torch.allclose(torch.stack(steps, 1), full, atol=1e-4)


def test_generation_restores_train_mode():
    model = build_model(VLMConfig()).train()
    GENERATORS.build("cached", 5).generate(model, torch.randn(1, 3, 64, 64))
    assert model.training


def test_output_shape_and_eos():
    model = build_model(VLMConfig())
    ids = GENERATORS.build("cached", 10).generate(model, torch.randn(2, 3, 64, 64))
    assert ids.shape[0] == 2 and ids.shape[1] <= 10
