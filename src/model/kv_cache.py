"""
KV caches. Attention ALWAYS calls `cache.update(layer, k, v, start)` and
attends over what it returns:
  NullKVCache   : training / uncached -- returns (k, v) unchanged.
  StaticKVCache : preallocated (L, B, H, T_max, d_head) buffers; writes the
                  new keys at [start, start+T) and returns the prefix
                  [0, start+T). No torch.cat, no reallocation per step.
"""
from abc import ABC, abstractmethod

import torch


class KVCache(ABC):
    @abstractmethod
    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor, start: int) -> tuple[torch.Tensor, torch.Tensor]:
        ...


class NullKVCache(KVCache):
    def update(self, layer, k, v, start):
        return k, v


NULL_CACHE = NullKVCache()


class StaticKVCache(KVCache):
    def __init__(self, n_layers, batch, n_heads, max_len, d_head, device=None, dtype=torch.float32):
        shape = (n_layers, batch, n_heads, max_len, d_head)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)

    def update(self, layer, k, v, start):
        end = start + k.shape[-2]
        self.k[layer, :, :, start:end] = k
        self.v[layer, :, :, start:end] = v
        return self.k[layer, :, :, :end], self.v[layer, :, :, :end]
