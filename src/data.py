"""
ShapeScenesDataset + collate_fn.

Dataset format produced by generate_data.py:

    data/
        train.pt
        val.pt
        test.pt
        test_heldout.pt
        meta.json

Each .pt file contains:
    {
        "images": Tensor[N, 3, 64, 64],
        "words": list[str],
    }
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .tokenizer import encode

IGNORE_INDEX = -100


class ShapeScenesDataset(Dataset):
    def __init__(self, root, split):
        root = Path(root)
        data = torch.load(root / f"{split}.pt", weights_only=False)

        self.images = data["images"]
        self.words = data["words"]

        assert len(self.images) == len(self.words)

    def __len__(self):
        return len(self.words)

    def __getitem__(self, idx):
        image = self.images[idx].float() / 255.0
        text_ids = encode(self.words[idx])

        return image, text_ids


def collate_fn(batch):
    """
    Each sample's text_ids = [c_0, ..., c_{L-1}, <eos>]  (length L+1, L = word length).

    decoder_input: (B, L_max)    -- letters ONLY (c_0..c_{L-1}), per row, never
                                     that row's own <eos>. Padded with id 0
                                     beyond each row's L (arbitrary -- padded
                                     input positions only feed later, already-
                                     ignored prediction slots; the causal mask
                                     blocks them from leaking into any valid
                                     earlier prediction).
    targets:       (B, L_max+1)  -- target[t] = c_t for t < L, target[L] = <eos>,
                                     target[t] = IGNORE_INDEX for t > L (padding).
                                     This is exactly each row's own text_ids,
                                     right-padded with IGNORE_INDEX to L_max+1.

    Caller does: logits = model(images, decoder_input)   # (B, n_visual+L_max, 27)
                 pred = logits[:, n_visual-1:, :]         # (B, L_max+1, 27)
                 loss = F.cross_entropy(pred.reshape(-1,27), targets.reshape(-1),
                                         ignore_index=IGNORE_INDEX)
    """
    images, text_ids_list = zip(*batch)
    images = torch.stack(images)  # (B, 3, 64, 64)

    lengths = [len(t) - 1 for t in text_ids_list]  # letter counts (exclude <eos>)
    L_max = max(lengths)
    B = len(batch)

    decoder_input = torch.zeros(B, L_max, dtype=torch.long)
    targets = torch.full((B, L_max + 1), IGNORE_INDEX, dtype=torch.long)

    for i, (t, L) in enumerate(zip(text_ids_list, lengths)):
        letters = torch.tensor(t[:-1], dtype=torch.long)  # length L, no <eos>
        full = torch.tensor(t, dtype=torch.long)           # length L+1, letters+<eos>
        decoder_input[i, :L] = letters
        targets[i, :L + 1] = full

    return images, decoder_input, targets