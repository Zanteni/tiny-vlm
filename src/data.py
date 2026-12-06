"""
Data pipeline: TokenizedSplit (storage) + PaddingPolicy + BatchSource.

Layout produced by generate_data.py:
    <root>/{train,val,test,test_heldout}.pt  ->  {"images": uint8 (N,3,64,64), "words": list[str]}

Performance choices (see docs/architecture.md):
  * words are tokenised ONCE at load into a padded (N, max_text_len+1)
    tensor; building a batch is a vectorised index-gather, no Python loop;
  * images stay uint8 until they reach the target device, where they are
    normalised (4x less memory traffic than shipping float32);
  * DeviceResidentSource keeps the whole split on the device (245 MB for
    train) -> no worker processes, no host->device copy per step.

Batch contract (unchanged from the original collate_fn):
    decoder_input (B, L)   letters only, padded with 0 (never a row's own <eos>)
    targets       (B, L+1) letters + <eos>, IGNORE_INDEX beyond
    loss slice:   logits[:, n_visual-1:]  vs  targets
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import DataLoader, Sampler

from .registry import Registry
from .tokenizer import EOS_ID, encode

IGNORE_INDEX = -100

PADDING_POLICIES: Registry[type["PaddingPolicy"]] = Registry("padding policy")
BATCH_SOURCES: Registry[type["BatchSource"]] = Registry("batch source")


# ------------------------------------------------------------------ batch
@dataclass
class Batch:
    images: torch.Tensor         # uint8 (B,3,S,S) until .to_device(); then float in [0,1]
    decoder_input: torch.Tensor  # (B, L)
    targets: torch.Tensor        # (B, L+1)

    def to_device(self, device) -> "Batch":
        return Batch(
            self.images.to(device, non_blocking=True).float().div_(255.0),
            self.decoder_input.to(device, non_blocking=True),
            self.targets.to(device, non_blocking=True),
        )

    def pin_memory(self) -> "Batch":       # called by DataLoader(pin_memory=True)
        return Batch(self.images.pin_memory(), self.decoder_input.pin_memory(), self.targets.pin_memory())

    def __iter__(self):                    # allows `images, inp, tgt = batch`
        return iter((self.images, self.decoder_input, self.targets))

    def __len__(self):
        return self.images.shape[0]


# --------------------------------------------------------------- padding
class PaddingPolicy(ABC):
    @abstractmethod
    def length(self, lengths: torch.Tensor) -> int:
        """Letter-count L to pad this batch to, given per-row letter counts."""


@PADDING_POLICIES.register("longest")
class PadToLongest(PaddingPolicy):
    """Least wasted compute; dynamic shapes (one .max() sync per batch)."""
    def __init__(self, max_text_len: int = 45):
        pass

    def length(self, lengths):
        return int(lengths.max())


@PADDING_POLICIES.register("fixed")
class PadToFixed(PaddingPolicy):
    """Static shapes (torch.compile-friendly, no sync); pads every batch to the max."""
    def __init__(self, max_text_len: int = 45):
        self.max_letters = max_text_len - 1   # max_text_len counts the <eos> step

    def length(self, lengths):
        return self.max_letters


# --------------------------------------------------------------- storage
class TokenizedSplit:
    def __init__(self, images: torch.Tensor, words: list[str], max_text_len: int = 45):
        assert len(images) == len(words)
        assert images.dtype == torch.uint8, "keep images uint8; normalisation happens on device"
        ids = [encode(w) for w in words]
        self.images = images
        self.tokens = torch.full((len(words), max_text_len + 1), IGNORE_INDEX, dtype=torch.long)
        for i, row in enumerate(ids):                                   # once, at load
            self.tokens[i, :len(row)] = torch.tensor(row)
        self.lengths = torch.tensor([len(r) - 1 for r in ids])          # letters, excl. <eos>
        self.words = list(words)

    @classmethod
    def load(cls, root, split, max_text_len: int = 45) -> "TokenizedSplit":
        data = torch.load(Path(root) / f"{split}.pt", weights_only=False)
        return cls(data["images"], data["words"], max_text_len)

    def __len__(self):
        return len(self.words)

    def to(self, device) -> "TokenizedSplit":
        self.images, self.tokens, self.lengths = (t.to(device) for t in (self.images, self.tokens, self.lengths))
        return self

    def gather(self, idx: torch.Tensor, padding: PaddingPolicy) -> Batch:
        """Vectorised batch build. idx on the same device as the storage."""
        L = padding.length(self.lengths[idx])
        targets = self.tokens[idx, :L + 1]
        letters = targets[:, :L]
        decoder_input = torch.where((letters >= 0) & (letters != EOS_ID), letters, torch.zeros_like(letters))
        return Batch(self.images[idx], decoder_input, targets)


def collate_words(images: torch.Tensor, words: list[str], padding: PaddingPolicy = None) -> Batch:
    """Convenience for tests / ad-hoc batches."""
    split = TokenizedSplit(images, words)
    return split.gather(torch.arange(len(words)), padding or PadToLongest())


# --------------------------------------------------------------- sources
class SampleOrder(ABC):
    @abstractmethod
    def __call__(self, n: int, epoch: int) -> torch.Tensor: ...


class SequentialOrder(SampleOrder):
    def __call__(self, n, epoch):
        return torch.arange(n)


class RandomOrder(SampleOrder):
    """Same permutation on every rank (shared seed), new one each epoch."""
    def __init__(self, seed: int = 0):
        self.seed = seed

    def __call__(self, n, epoch):
        return torch.randperm(n, generator=torch.Generator().manual_seed(self.seed + epoch))


class ShardedIndexSampler(Sampler):
    """Yields index batches for THIS rank: the epoch's order, strided by rank
    so processes see disjoint shards, chunked into batches. With drop_last
    every batch has the same size (stable shapes, no tiny last step)."""

    def __init__(self, n, batch_size, order: SampleOrder, drop_last, rank=0, world_size=1, device="cpu"):
        self.n, self.batch_size, self.order, self.drop_last = n, batch_size, order, drop_last
        self.rank, self.world_size, self.device = rank, world_size, device
        self.epoch = 0

    def _shard_size(self):
        return len(range(self.rank, self.n, self.world_size))

    def _usable(self):
        full = self._shard_size() // self.batch_size * self.batch_size
        return max(full, self._shard_size() * (not self.drop_last))

    def __iter__(self):
        shard = self.order(self.n, self.epoch)[self.rank::self.world_size].to(self.device)
        self.epoch += 1
        return iter(shard[:self._usable()].split(self.batch_size))

    def __len__(self):
        return -(-self._usable() // self.batch_size)   # ceil division


def build_order(shuffle: bool, seed: int) -> SampleOrder:
    return RandomOrder(seed) if shuffle else SequentialOrder()


class BatchSource(ABC):
    """Produces device-ready Batches for one rank."""

    def __init__(self, split: TokenizedSplit, padding: PaddingPolicy, device, batch_size,
                 shuffle, drop_last, rank=0, world_size=1, seed=0, num_workers=0):
        self.split, self.padding, self.device = split, padding, torch.device(device)

    @abstractmethod
    def epoch(self) -> Iterator[Batch]:
        """One pass over this rank's shard."""

    def forever(self) -> Iterator[Batch]:
        for _ in count():
            yield from self.epoch()


@BATCH_SOURCES.register("device_resident")
class DeviceResidentSource(BatchSource):
    def __init__(self, split, padding, device, batch_size, shuffle, drop_last,
                 rank=0, world_size=1, seed=0, num_workers=0):
        super().__init__(split, padding, device, batch_size, shuffle, drop_last)
        self.split = split.to(self.device)
        self.sampler = ShardedIndexSampler(len(split), batch_size, build_order(shuffle, seed), drop_last,
                                           rank, world_size, device=self.device)

    def epoch(self):
        for idx in self.sampler:
            yield self.split.gather(idx, self.padding).to_device(self.device)

    def __len__(self):
        return len(self.sampler)


class _IndexBatchDataset(torch.utils.data.Dataset):
    """dataset[list_of_indices] -> uint8 Batch (built inside the worker)."""
    def __init__(self, split, padding):
        self.split, self.padding = split, padding

    def __len__(self):
        return len(self.split)

    def __getitem__(self, idx):
        return self.split.gather(torch.as_tensor(idx), self.padding)


@BATCH_SOURCES.register("dataloader")
class DataLoaderSource(BatchSource):
    """Classic CPU workers + pinned memory; for data that doesn't fit on device."""
    def __init__(self, split, padding, device, batch_size, shuffle, drop_last,
                 rank=0, world_size=1, seed=0, num_workers=2):
        super().__init__(split, padding, device, batch_size, shuffle, drop_last)
        sampler = ShardedIndexSampler(len(split), batch_size, build_order(shuffle, seed), drop_last,
                                      rank, world_size)
        self.loader = DataLoader(
            _IndexBatchDataset(split, padding),
            sampler=sampler, batch_size=None,              # sampler already yields batches
            num_workers=num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=num_workers > 0,
        )

    def epoch(self):
        for batch in self.loader:
            yield batch.to_device(self.device)

    def __len__(self):
        return len(self.loader)
