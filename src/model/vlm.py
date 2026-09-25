"""
TinyVLM: image -> CNN encoder -> adapter -> visual tokens ++ text tokens
-> Transformer decoder -> LM head -> 27 logits.

forward()  : teacher-forcing training pass, full sequence, full mask.
generate() : L1 baseline -- uncached greedy decoding. Recomputes the
             full forward every step (O(T^3) total attention work).
             Deliberately naive; a cached generate() is a SEPARATE
             method/code path added later (see chat), not a flag here.
"""
import torch
import torch.nn as nn

from .rope import build_visual_positions, build_text_positions
from .attention import build_prefix_lm_mask


class TinyVLM(nn.Module):
    def __init__(self, encoder, adapter, decoder, vocab_size, d_model, eos_id=26):
        super().__init__()
        self.encoder = encoder
        self.adapter = adapter
        self.decoder = decoder
        self.text_embed = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)
        self.eos_id = eos_id

        H, W = encoder.out_grid
        self.H, self.W = H, W
        self.n_visual = H * W
        self.grid_extent = max(H, W)

        # Visual positions never change (fixed H, W) -- cache once,
        # exclude from the checkpoint (mirrors ELT's persistent=False
        # RoPE-cache buffers). Only the text tail is rebuilt per batch.
        v_row, v_col = build_visual_positions(H, W)
        self.register_buffer("v_row", v_row, persistent=False)
        self.register_buffer("v_col", v_col, persistent=False)

    def _decode(self, visual_tokens, text_ids):
        # visual_tokens: (B, n_visual, d_model)
        # text_ids:      (B, n_text) long, decoder input ids (no <eos> fed in)
        B = visual_tokens.shape[0]
        n_text = text_ids.shape[1]
        device = visual_tokens.device

        if n_text > 0:
            text_tokens = self.text_embed(text_ids)                       # (B, n_text, d_model)
            t_row, t_col = build_text_positions(n_text, self.grid_extent, device=device)
        else:
            text_tokens = visual_tokens.new_zeros(B, 0, visual_tokens.shape[-1])
            t_row = torch.empty(0, dtype=torch.long, device=device)
            t_col = torch.empty(0, dtype=torch.long, device=device)

        x = torch.cat([visual_tokens, text_tokens], dim=1)                # (B, n_visual+n_text, d_model)
        mask = build_prefix_lm_mask(self.n_visual, n_text, device=device)
        row_idx = torch.cat([self.v_row, t_row])
        col_idx = torch.cat([self.v_col, t_col])

        x = self.decoder(x, mask, row_idx, col_idx)
        return self.lm_head(x)                                            # (B, T, vocab_size)

    def forward(self, images, text_ids):
        # images: (B, 3, image_size, image_size)
        # text_ids: (B, n_text) -- letters only, teacher forcing (no <eos> as input)
        feat = self.encoder(images)          # (B, C, H, W)
        visual_tokens = self.adapter(feat)   # (B, n_visual, d_model)
        return self._decode(visual_tokens, text_ids)
        # Caller slices logits[:, n_visual-1:, :] against targets
        # [char_0 ... char_{n-1}, <eos>] for the loss -- last visual
        # token predicts char_0, each text position t predicts t+1,
        # the final text position predicts <eos>.

    @torch.no_grad()
    def generate(self, images, max_len=45):
        self.eval()
        B = images.shape[0]
        device = images.device

        feat = self.encoder(images)
        visual_tokens = self.adapter(feat)

        generated = torch.zeros(B, 0, dtype=torch.long, device=device)
        finished = torch.zeros(B, dtype=torch.bool, device=device)

        for _ in range(max_len):
            logits = self._decode(visual_tokens, generated)   # full recompute, every step
            next_id = logits[:, -1, :].argmax(dim=-1)          # (B,) last position = next char
            next_id = torch.where(finished, torch.full_like(next_id, self.eos_id), next_id)
            generated = torch.cat([generated, next_id.unsqueeze(1)], dim=1)
            finished = finished | (next_id == self.eos_id)
            if finished.all():
                break

        return generated  # (B, <=max_len), each row ends at its <eos>