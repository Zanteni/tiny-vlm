"""
2-D axial RoPE for the visual prefix, continuous 1-D RoPE for text.

Design (matches Qwen2-VL's M-RoPE pattern):
- head_dim is split into two equal halves: a "row" half and a "col" half.
- Visual token at grid position (r, c) rotates its row-half by r and its
  col-half by c.
- Text tokens have no natural (r, c); they get a single scalar index that
  continues past the grid extent, applied identically to BOTH halves.
  This makes text-text relative rotation reduce to standard 1-D RoPE
  (same delta on both halves), while text-visual attention still sees
  the row/col structure through the visual side.

Shapes:
  H, W        : visual grid size (e.g. 8, 8)
  n_visual    = H * W
  head_dim    : must be divisible by 4 (2 halves x 2 per rotation pair)
"""
import torch


def build_visual_positions(H, W, device=None):
    """
    (row_idx, col_idx), each (H*W,) -- the visual grid's true (r, c),
    raster order. H and W are fixed for the model's whole lifetime, so
    the caller (the module that owns H, W) should compute this ONCE and
    cache it as a non-persistent buffer, not rebuild it every forward --
    mirrors register_buffer(..., persistent=False) in the ELT codebase
    for its RoPE cos/sin cache: cheap to recompute, so it's excluded
    from the checkpoint, but still not worth recomputing every step.
    """
    rows = torch.arange(H, device=device).repeat_interleave(W)   # (H*W,)
    cols = torch.arange(W, device=device).repeat(H)               # (H*W,)
    return rows, cols


def build_text_positions(n_text, grid_extent, device=None):
    """
    (row_idx, col_idx), each (n_text,) -- a shared scalar index per text
    token, starting at grid_extent (= max(H, W)) and applied identically
    to both halves. This DOES need rebuilding every batch (n_text
    varies), but it's O(n_text) and trivial next to the visual half.
    """
    text_pos = torch.arange(grid_extent, grid_extent + n_text, device=device)
    return text_pos, text_pos


def build_axial_positions(H, W, n_text, device=None):
    """
    Convenience wrapper: build_visual_positions ++ build_text_positions.
    Returns (row_idx, col_idx), each (H*W + n_text,).
    Prefer calling the two halves separately and caching the visual one
    when H, W are fixed across calls (i.e. always, in this project).
    """
    v_row, v_col = build_visual_positions(H, W, device=device)
    t_row, t_col = build_text_positions(n_text, grid_extent=max(H, W), device=device)
    return torch.cat([v_row, t_row]), torch.cat([v_col, t_col])


def _rope_freqs(dim_half, base=10000.0, device=None):
    # dim_half must be even (it's rotated in pairs)
    inv_freq = 1.0 / (base ** (torch.arange(0, dim_half, 2, device=device).float() / dim_half))
    return inv_freq  # (dim_half // 2,)


def _apply_rope_1d(x, pos_idx, inv_freq):
    """
    x:        (B, H, T, dim_half)
    pos_idx:  (T,)
    inv_freq: (dim_half // 2,)
    Standard rotate-half RoPE on a single dim_half chunk.
    """
    freqs = torch.outer(pos_idx.float(), inv_freq)          # (T, dim_half//2)
    emb = torch.cat([freqs, freqs], dim=-1)                 # (T, dim_half)
    cos = emb.cos()[None, None, :, :]                       # (1,1,T,dim_half)
    sin = emb.sin()[None, None, :, :]

    x1, x2 = x.chunk(2, dim=-1)
    rotated = torch.cat([-x2, x1], dim=-1)
    return x * cos + rotated * sin


def apply_axial_rope(q, k, row_idx, col_idx, base=10000.0):
    """
    q, k: (B, n_heads, T, head_dim)   head_dim divisible by 4
    row_idx, col_idx: (T,)  from build_axial_positions
    Applies rotation to Q and K only (never V).

    Note: if row_idx == col_idx == 0 everywhere, cos=1/sin=0 for every
    position -> this reduces to the identity transform. Useful for
    isolating the raw attention op in tests.
    """
    head_dim = q.shape[-1]
    assert head_dim % 4 == 0, "head_dim must be divisible by 4 for axial RoPE"
    half = head_dim // 2

    inv_freq = _rope_freqs(half, base=base, device=q.device)

    def rotate(x):
        x_row, x_col = x[..., :half], x[..., half:]
        x_row = _apply_rope_1d(x_row, row_idx, inv_freq)
        x_col = _apply_rope_1d(x_col, col_idx, inv_freq)
        return torch.cat([x_row, x_col], dim=-1)

    return rotate(q), rotate(k)