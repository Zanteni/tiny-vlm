"""
Shape contract, formalized as pytest (was previously ad hoc smoke tests in
chat). Run: pytest tests/test_shapes.py -v
"""
import torch

from src.model.builders import VLMConfig, build_model
from src.data import collate_fn, IGNORE_INDEX
from src.tokenizer import encode


def test_param_budget():
    cfg = VLMConfig()
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    assert 1_000_000 <= n_params <= 3_000_000, f"{n_params:,} params outside 1-3M budget"


def test_encoder_grid_matches_worked_example():
    cfg = VLMConfig()
    model = build_model(cfg)
    assert model.encoder.out_grid == (8, 8)
    assert model.encoder.out_channels == 128
    assert model.n_visual == 64


def test_forward_shape_largeredcircle():
    cfg = VLMConfig()
    model = build_model(cfg)
    B = 4
    images = torch.randn(B, 3, 64, 64)
    letters = encode("largeredcircle")[:-1]           # 14 letters, no <eos>
    text_ids = torch.tensor([letters] * B)             # (B, 14)

    logits = model(images, text_ids)
    assert logits.shape == (B, 64 + 14, 27)

    pred = logits[:, model.n_visual - 1:, :]
    assert pred.shape == (B, 15, 27)   # 14 letters + <eos> = 15 predictions


def test_collate_no_eos_leaked_into_input():
    words = ["cat", "largeredcircle"]
    batch = [(torch.randn(3, 64, 64), encode(w)) for w in words]
    images, decoder_input, targets = collate_fn(batch)

    cat_len = len(encode("cat")) - 1  # 3 letters
    assert decoder_input[0, :cat_len].tolist() == encode("cat")[:-1]
    assert targets[0, cat_len].item() == 26  # <eos> target right after last real letter
    assert (targets[0, cat_len + 1:] == IGNORE_INDEX).all()


def test_generate_output_shape():
    cfg = VLMConfig()
    model = build_model(cfg)
    images = torch.randn(2, 3, 64, 64)
    ids = model.generate(images, max_len=10)
    assert ids.shape[0] == 2
    assert ids.shape[1] <= 10