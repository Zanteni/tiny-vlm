"""
Equivalence test required by the brief: our handwritten attention op must
match F.scaled_dot_product_attention to ~1e-5 in float32, same mask.
F.scaled_dot_product_attention is allowed here ONLY as ground truth
(forbidden inside the model itself).

We isolate the attention OP (Q,K,V,mask -> weighted sum) from RoPE by
setting all position indices to 0, which makes axial RoPE the identity
(cos(0)=1, sin(0)=0 for every frequency) -- see rope.apply_axial_rope.
"""
import math
import torch
import torch.nn.functional as F

from src.model.attention import MultiHeadAttention, build_prefix_lm_mask


def test_attention_matches_sdpa():
    torch.manual_seed(0)
    B, n_visual, n_text, d_model, n_heads = 2, 8, 5, 32, 4
    T = n_visual + n_text

    mha = MultiHeadAttention(d_model, n_heads)
    x = torch.randn(B, T, d_model)
    mask = build_prefix_lm_mask(n_visual, n_text)
    zero_idx = torch.zeros(T, dtype=torch.long)  # forces RoPE = identity

    # --- our attention, computed the same way forward() does it ---
    H, Dh = mha.n_heads, mha.d_head
    q = mha.w_q(x).view(B, T, H, Dh).transpose(1, 2)
    k = mha.w_k(x).view(B, T, H, Dh).transpose(1, 2)
    v = mha.w_v(x).view(B, T, H, Dh).transpose(1, 2)
    # RoPE intentionally skipped here (identity at pos 0) to isolate the op

    our_scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)
    our_scores = our_scores.masked_fill(~mask[None, None, :, :], float("-inf"))
    our_attn = torch.softmax(our_scores, dim=-1)
    our_out = our_attn @ v
    our_out = our_out.transpose(1, 2).contiguous().view(B, T, d_model)
    our_out = mha.w_o(our_out)

    # sanity: the full module at pos 0 must match this exactly (RoPE = identity)
    module_out = mha(x, mask, zero_idx, zero_idx)
    assert torch.allclose(our_out, module_out, atol=1e-6)

    # --- reference: F.scaled_dot_product_attention, same mask ---
    attn_bias = torch.zeros(T, T)
    attn_bias.masked_fill_(~mask, float("-inf"))
    ref_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
    ref_out = ref_out.transpose(1, 2).contiguous().view(B, T, d_model)
    ref_out = mha.w_o(ref_out)

    max_diff = (our_out - ref_out).abs().max().item()
    assert max_diff < 1e-5, f"max diff {max_diff} exceeds 1e-5 tolerance"


if __name__ == "__main__":
    test_attention_matches_sdpa()
    print("OK: handwritten attention matches F.scaled_dot_product_attention")