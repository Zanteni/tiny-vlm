"""
Equivalence test required by the brief: the handwritten attention op must
match F.scaled_dot_product_attention to ~1e-5 in float32, same mask.
SDPA is allowed here ONLY as ground truth (forbidden inside the model).
"""
import torch
import torch.nn.functional as F

from src.model.attention import AttentionContext, MultiHeadAttention
from src.model.config import VLMConfig
from src.model.kv_cache import NULL_CACHE
from src.model.masks import PrefixLMMask, build_prefix_lm_mask
from src.model.rope import NoPositionalEncoding


def test_attention_matches_sdpa():
    torch.manual_seed(0)
    B, n_visual, n_text, d_model, n_heads = 2, 8, 5, 32, 4
    T = n_visual + n_text
    cfg = VLMConfig(d_model=d_model, n_heads=n_heads, max_text_len=n_text)

    mha = MultiHeadAttention(d_model, n_heads)
    mask = PrefixLMMask(cfg, n_visual)
    x = torch.randn(B, T, d_model)

    # module output with positions disabled (isolates the attention op)
    ctx = AttentionContext(0, NoPositionalEncoding(), mask, NULL_CACHE)
    ours = mha(x, ctx)

    q, k, v = mha.project_qkv(x)
    bias = torch.zeros(T, T).masked_fill_(~build_prefix_lm_mask(n_visual, n_text), float("-inf"))
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    ref = mha.w_o(ref.transpose(1, 2).reshape(B, T, d_model))

    max_diff = (ours - ref).abs().max().item()
    assert max_diff < 1e-5, f"max diff {max_diff} exceeds 1e-5 tolerance"


def test_prefix_lm_mask_blocks():
    m = build_prefix_lm_mask(3, 2)
    assert m[:3, :3].all()            # visual <-> visual
    assert not m[:3, 3:].any()        # visual never sees text
    assert m[3:, :3].all()            # text sees all visual
    assert m[3, 3] and not m[3, 4]    # text causal
