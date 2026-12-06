"""AxialRoPE (precomputed tables, sliced by start) must equal the original
per-call reference implementation, for full sequences and for slices."""

import torch

from tinyvlm.model.config import VLMConfig
from tinyvlm.model.rope import AxialRoPE, apply_axial_rope, build_axial_positions


def test_axial_rope_matches_reference():
    torch.manual_seed(0)
    cfg = VLMConfig()
    H = W = 8
    rope = AxialRoPE(cfg, (H, W))
    n_text = 17
    T = H * W + n_text
    q, k = torch.randn(2, cfg.n_heads, T, cfg.d_head), torch.randn(2, cfg.n_heads, T, cfg.d_head)

    row, col = build_axial_positions(H, W, n_text)
    ref_q, ref_k = apply_axial_rope(q, k, row, col, base=cfg.rope_base)
    our_q, our_k = rope.rotate(q, k, start=0)
    assert torch.allclose(our_q, ref_q, atol=1e-5) and torch.allclose(our_k, ref_k, atol=1e-5)

    # a single cached-decoding slot at position s equals row s of the full result
    s = H * W + 5
    one_q, _ = rope.rotate(q[:, :, s : s + 1], k[:, :, s : s + 1], start=s)
    assert torch.allclose(one_q, ref_q[:, :, s : s + 1], atol=1e-5)


def test_rope_preserves_norm():
    rope = AxialRoPE(VLMConfig(), (8, 8))
    q = torch.randn(1, 8, 70, 32)
    rq, _ = rope.rotate(q, q, 0)
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-4)
