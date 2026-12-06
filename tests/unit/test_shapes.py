"""Shape contract + param budget + batch construction."""

import pytest
import torch

from tinyvlm.data import EOS_ID, IGNORE_INDEX, PadToFixed, collate_words, encode
from tinyvlm.model.builders import VLMConfig, build_model


def test_param_budget():
    n_params = sum(p.numel() for p in build_model(VLMConfig()).parameters())
    assert 1_000_000 <= n_params <= 3_000_000, f"{n_params:,} params outside 1-3M budget"


def test_encoder_grid_matches_worked_example():
    model = build_model(VLMConfig())
    assert model.visual.encoder.out_grid == (8, 8)
    assert model.visual.encoder.out_channels == 128
    assert model.n_visual == 64


@pytest.mark.parametrize("tokenizer", ["cnn", "blind"])
def test_forward_shape_largeredcircle(tokenizer):
    model = build_model(VLMConfig(visual_tokenizer=tokenizer))
    letters = encode("largeredcircle")[:-1]  # 14 letters, no <eos>
    logits = model(torch.randn(4, 3, 64, 64), torch.tensor([letters] * 4))
    assert logits.shape == (4, 64 + 14, 27)
    assert logits[:, model.n_visual - 1 :].shape == (4, 15, 27)  # 14 letters + <eos>


def test_batch_no_eos_leaked_into_input():
    words = ["cat", "largeredcircle"]
    batch = collate_words(torch.zeros(2, 3, 64, 64, dtype=torch.uint8), words)
    assert batch.decoder_input.shape == (2, 14) and batch.targets.shape == (2, 15)
    assert batch.decoder_input[0, :3].tolist() == encode("cat")[:-1]
    assert (batch.decoder_input != EOS_ID).all()  # <eos> never fed as input
    assert batch.targets[0, 3].item() == EOS_ID
    assert (batch.targets[0, 4:] == IGNORE_INDEX).all()
    assert batch.targets[1].tolist() == encode("largeredcircle")


def test_fixed_padding_static_shape():
    batch = collate_words(torch.zeros(1, 3, 64, 64, dtype=torch.uint8), ["cat"], PadToFixed(45))
    assert batch.decoder_input.shape == (1, 44) and batch.targets.shape == (1, 45)


def test_blind_model_ignores_image():
    model = build_model(VLMConfig(visual_tokenizer="blind")).eval()
    text = torch.tensor([encode("large")[:-1]] * 2)
    a, b = model(torch.randn(2, 3, 64, 64), text), model(torch.randn(2, 3, 64, 64), text)
    assert torch.equal(a, b)


def test_text_longer_than_tables_is_rejected():
    model = build_model(VLMConfig(max_text_len=8))
    with pytest.raises(AssertionError, match="exceeds max_text_len"):
        model(torch.randn(1, 3, 64, 64), torch.zeros(1, 9, dtype=torch.long))
