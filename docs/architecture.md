# TinyVLM — Architecture & Design Rationale

This document justifies the structure of the code with UML (Mermaid, renders
on GitHub/VS Code). Every class below exists in `src/tinyvlm/`; nothing here is
aspirational.

## Design rule: polymorphism over conditionals

Behaviour that *varies* (which encoder, which positional encoding, which mask,
cached vs uncached decoding, which logger, which data pipeline, which timer)
is expressed as **an abstract base class + interchangeable implementations**,
selected **once, by name, from a config** through a `Registry`.

Conditionals are allowed only in two places:

1. **The composition root** (`build_*` factories, `train.py`), where an object
   graph is assembled — e.g. "only rank 0 gets a checkpointer".
2. **Genuine data-dependent control flow** — "did val loss improve?",
   "has every sequence emitted `<eos>`?", "is it time for a periodic callback?".

Where a branch would only exist to *skip* work, a **Null Object** replaces it
(`NullKVCache`, `NullLogger`, `NullCheckpointer`, `NoPositionalEncoding`,
`NullMemoryMeter`): the caller always calls the same method, and the "do
nothing" implementation simply does nothing.

Why this scales: adding a ViT tokenizer, a sliding-window mask, beam search or
a TensorBoard logger is **one new class + one `@REGISTRY.register("name")`
line**. No existing file's control flow changes (open/closed principle), and
every variant is exercised through the same interface the tests already cover.

---

## 1. Model — class diagram

```mermaid
classDiagram
    direction LR

    class Registry~T~ {
        +register(name) decorator
        +get(name) T
        +build(name, *args) instance
        +names() list
    }

    class TinyVLM {
        +visual: VisualTokenizer
        +decoder: TransformerDecoder
        +positions: PositionalEncoding
        +mask: AttentionMask
        +text_embed: Embedding
        +lm_head: Linear
        +n_visual: int
        +max_seq_len: int
        +forward(images, text_ids) logits
        +encode_images(images) visual_tokens
        +embed_text(ids) text_tokens
        +decode(x, ctx) logits
        +context(start, cache) AttentionContext
        +new_kv_cache(batch) StaticKVCache
    }

    class VisualTokenizer {
        <<abstract>>
        +grid: (H, W)
        +n_visual: int
        +forward(images)* (B, n_visual, d)
    }
    class CNNVisualTokenizer {
        +encoder: CNNEncoder
        +adapter: Adapter
    }
    class BlindVisualTokenizer {
        +tokens: Parameter
        note: ignores pixels
    }
    VisualTokenizer <|-- CNNVisualTokenizer
    VisualTokenizer <|-- BlindVisualTokenizer
    CNNVisualTokenizer *-- CNNEncoder
    CNNVisualTokenizer *-- Adapter

    class PositionalEncoding {
        <<abstract>>
        +rotate(q, k, start)* (q, k)
    }
    class AxialRoPE {
        -cos: buffer (T_max, d_head)
        -sin: buffer (T_max, d_head)
    }
    class NoPositionalEncoding
    PositionalEncoding <|-- AxialRoPE
    PositionalEncoding <|-- NoPositionalEncoding

    class AttentionMask {
        <<abstract>>
        +apply(scores, start)* scores
    }
    class PrefixLMMask {
        -blocked: buffer (T_max, T_max)
    }
    class CausalMask {
        -blocked: buffer (T_max, T_max)
    }
    AttentionMask <|-- PrefixLMMask
    AttentionMask <|-- CausalMask

    class KVCache {
        <<abstract>>
        +update(layer, k, v, start)* (k, v)
    }
    class NullKVCache
    class StaticKVCache {
        -k: (L, B, H, T_max, d_head)
        -v: (L, B, H, T_max, d_head)
    }
    KVCache <|-- NullKVCache
    KVCache <|-- StaticKVCache

    class AttentionContext {
        <<dataclass>>
        +start: int
        +positions: PositionalEncoding
        +mask: AttentionMask
        +cache: KVCache
    }

    class TransformerDecoder {
        +blocks: DecoderBlock[n_layers]
        +ln_f: LayerNorm
        +forward(x, ctx)
    }
    class DecoderBlock {
        +attn: MultiHeadAttention
        +mlp: MLP
    }
    class MultiHeadAttention {
        +qkv: Linear(d, 3d)
        +w_o: Linear(d, d)
        +layer_idx: int
        +forward(x, ctx)
    }

    TinyVLM *-- VisualTokenizer
    TinyVLM *-- TransformerDecoder
    TinyVLM *-- PositionalEncoding
    TinyVLM *-- AttentionMask
    TransformerDecoder *-- DecoderBlock
    DecoderBlock *-- MultiHeadAttention
    DecoderBlock *-- MLP
    MultiHeadAttention ..> AttentionContext : reads
    AttentionContext o-- PositionalEncoding
    AttentionContext o-- AttentionMask
    AttentionContext o-- KVCache
```

**Why each abstraction exists**

| Abstraction | Variants | What it buys |
|---|---|---|
| `VisualTokenizer` | `cnn`, `blind` | The **blind baseline** required by the brief is the *same model* with the image path swapped for learned constant tokens: identical decoder, positions, mask, token count and optimizer. The only variable changed is "can it see the image" — a controlled experiment by construction. |
| `PositionalEncoding` | `axial_rope`, `none` | RoPE cos/sin are **precomputed once** for every sequence position (visual `(r,c)` + text `p`) as buffers, then sliced by `start`. The old code recomputed `outer/cos/sin` in every layer on every forward. `none` is a one-line ablation. |
| `AttentionMask` | `prefix_lm`, `causal` | Mask is a precomputed `(T_max, T_max)` buffer sliced as `[start:start+q, :start+q]`. The **same slice** serves training (`start=0`), prefill, and one-token cached steps — no special case for inference. `causal` answers "does bidirectional visual attention matter?" |
| `KVCache` | `NullKVCache`, `StaticKVCache` | Attention always calls `cache.update(...)`. Training passes the null cache (identity); cached decoding passes a **preallocated** cache (no `torch.cat` reallocations per step). One attention implementation, no `if cache is not None`. |
| `AttentionContext` | — | Bundles "where am I and how do I attend" so a new concern (e.g. ALiBi slopes) doesn't change every layer's signature. |

`MultiHeadAttention` is still hand-written (`q @ kᵀ · d⁻½ → mask → softmax → @ v`)
as the brief requires; QKV is now one fused `Linear(d, 3d)` (same parameter
count as three bias-free projections, one GEMM instead of three).

---

## 2. Inference — Template Method + Strategy

```mermaid
classDiagram
    direction LR
    class Generator {
        <<abstract>>
        +max_len: int
        +generate(model, images) ids
        #prefill(model, images)* (logits, state)
        #step(model, state, generated)* logits
    }
    class NaiveGreedyGenerator {
        recompute full sequence every step
        O(T) forwards of length O(T)
    }
    class CachedGreedyGenerator {
        prefill visual once into StaticKVCache
        then 1 token per step
    }
    Generator <|-- NaiveGreedyGenerator
    Generator <|-- CachedGreedyGenerator
    CachedGreedyGenerator ..> StaticKVCache : creates
    Generator ..> TinyVLM : uses
```

`Generator.generate` is the **template method**: it owns the shared loop
(argmax, `<eos>` freezing, early exit, train/eval mode restore). Subclasses
only say how to *start* and how to *advance*. The naive path is kept on purpose:
it is the correctness oracle (`tests/unit/test_generation.py` asserts cached ==
naive token-for-token) and the benchmark baseline.

```mermaid
sequenceDiagram
    participant G as CachedGreedyGenerator
    participant M as TinyVLM
    participant C as StaticKVCache
    G->>M: encode_images(images)
    G->>M: new_kv_cache(B)
    M-->>G: C
    G->>M: decode(visual, ctx(start=0, cache=C))
    M->>C: update(layer, k, v, 0..63) per layer
    M-->>G: logits[:, -1] -> char_0
    loop t = 0 .. until all <eos>
        G->>M: decode(embed(char_t), ctx(start=64+t, cache=C))
        M->>C: update(layer, k, v, 64+t) -> K,V[:64+t+1]
        M-->>G: logits -> char_{t+1}
    end
```

---

## 3. Training — Strategy + Observer + Null Object

```mermaid
classDiagram
    direction LR
    class Trainer {
        +state: TrainState
        +fit()
        +train_step(batch) loss
        +validate() float
    }
    class TrainState {
        <<dataclass>>
        +step: int
        +best_val_loss: float
    }
    class Objective {
        <<abstract>>
        +__call__(model, batch)* LossOutput
    }
    class NextTokenCrossEntropy

    class BatchSource {
        <<abstract>>
        +epoch(epoch)* Iterator~Batch~
        +forever() Iterator~Batch~
    }
    class DeviceResidentSource {
        whole split lives on device
        index-gather, zero workers
    }
    class DataLoaderSource {
        workers + pinned memory
    }
    class PaddingPolicy {
        <<abstract>>
        +length(lengths)* int
    }
    class PadToLongest
    class PadToFixed

    class LRSchedule {
        <<abstract>>
        +__call__(step)* float
    }
    class ConstantSchedule
    class WarmupCosineSchedule

    class Callback {
        <<abstract>>
        +on_step_end(trainer)
        +on_train_end(trainer)
    }
    class PeriodicCallback {
        <<abstract>>
        +every: int
        #run(trainer)*
    }
    class TrainLossLogger
    class Validation
    class PeriodicCheckpoint
    class SampleLogger
    class FinalCheckpoint

    class Logger {
        <<abstract>>
        +log(metrics, step)*
        +log_samples(rows, step)*
    }
    class ConsoleLogger
    class WandbLogger
    class CompositeLogger
    class NullLogger

    class Checkpointer {
        +save(name, trainer)
        +restore(path, trainer)
    }
    class NullCheckpointer

    Trainer *-- TrainState
    Trainer o-- Objective
    Trainer o-- BatchSource
    Trainer o-- LRSchedule
    Trainer o-- "many" Callback
    Trainer o-- Logger
    Objective <|-- NextTokenCrossEntropy
    BatchSource <|-- DeviceResidentSource
    BatchSource <|-- DataLoaderSource
    BatchSource o-- PaddingPolicy
    PaddingPolicy <|-- PadToLongest
    PaddingPolicy <|-- PadToFixed
    LRSchedule <|-- ConstantSchedule
    LRSchedule <|-- WarmupCosineSchedule
    Callback <|-- PeriodicCallback
    Callback <|-- FinalCheckpoint
    PeriodicCallback <|-- TrainLossLogger
    PeriodicCallback <|-- Validation
    PeriodicCallback <|-- PeriodicCheckpoint
    PeriodicCallback <|-- SampleLogger
    Logger <|-- ConsoleLogger
    Logger <|-- WandbLogger
    Logger <|-- CompositeLogger
    Logger <|-- NullLogger
    Checkpointer <|-- NullCheckpointer
    Validation o-- Checkpointer
    SampleLogger o-- Generator
```

The old loop was a single function with five `if step % N == 0` blocks and
`if wandb_enabled … else print`. Now the trainer only knows *"run a step, then
notify every callback"*; each periodic concern is its own class, and the
logger/checkpointer are Null Objects on non-main ranks, so callbacks never ask
"am I rank 0?".

### Performance decisions (and how to measure them)

| Decision | Why | Measured by |
|---|---|---|
| `DeviceResidentSource` (default) | 20k×3×64×64 uint8 = 245 MB: the whole split fits on a Colab GPU. Batches become one index-gather on device — no worker processes, no host→device copy per step. For a ~2.4M-param model, input overhead otherwise dominates step time. | `benchmark.py` train-step ms, swap `data_pipeline` |
| Images kept **uint8** until on device | 4× less memory traffic; normalisation (`/255`) runs on the device. | — |
| Pre-tokenised targets | Words tokenised once at load into a padded `(N, 46)` tensor; batch building is vectorised (no per-row Python loop in `collate_fn`). | — |
| `PadToLongest` vs `PadToFixed` | Longest = less wasted compute; Fixed = static shapes (friendlier to `torch.compile`, no `.max()` sync). A real trade-off, so both are offered. | `benchmark.py`, `padding:` |
| Loss accumulated **on device**, `.item()` only every `log_every` steps | `loss.item()` every step forces a GPU→CPU sync and stalls the async queue. | step time |
| Precomputed RoPE tables & masks | Removed per-layer, per-forward `outer/cos/sin/tril`. | — |
| Fused QKV | One GEMM instead of three. | — |
| Warmup + cosine LR | Standard, stable for small transformers; `constant` is kept for ablation. | val loss curves |
| `StaticKVCache` | Generation goes from O(T) forwards of length O(T) to one prefill + O(T) one-token forwards. | `benchmark.py` naive vs cached |
| Timers are polymorphic (`CudaEventTimer` synchronises; `WallClockTimer` for CPU) | GPU calls are async — naive wall-clock timing measures only kernel *launch*. | — |

---

## 4. Evaluation & benchmarking

```mermaid
classDiagram
    direction LR
    class Metric {
        <<abstract>>
        +update(preds, targets)*
        +compute()* dict
    }
    class ExactMatch
    class CharacterErrorRate
    class PerAttributeAccuracy
    Metric <|-- ExactMatch
    Metric <|-- CharacterErrorRate
    Metric <|-- PerAttributeAccuracy

    class Timer {
        <<abstract>>
        +start()*
        +stop()* ms
    }
    class WallClockTimer
    class CudaEventTimer
    Timer <|-- WallClockTimer
    Timer <|-- CudaEventTimer

    class MemoryMeter {
        <<abstract>>
        +reset()*
        +peak_mb()* float|None
    }
    class CudaMemoryMeter
    class NullMemoryMeter
    MemoryMeter <|-- CudaMemoryMeter
    MemoryMeter <|-- NullMemoryMeter

    class Workload {
        <<abstract>>
        +items_per_run: int
        +run()*
    }
    class TrainStepWorkload
    class GenerationWorkload
    Workload <|-- TrainStepWorkload
    Workload <|-- GenerationWorkload
    GenerationWorkload o-- Generator
```

The timer and memory meter are chosen by **device type** from a registry
(`TIMERS.get(device.type)`), so the benchmark loop is identical on CPU and GPU.

---

## 5. Package layout and reproducibility

```mermaid
flowchart LR
    cli["cli/
(argparse only)"] --> training["training/factory
(composition root)"]
    cli --> evaluation
    cli --> benchmark
    training --> model
    training --> data
    training --> inference
    training --> repro["reproducibility
(seed · DeterminismPolicy · run_info)"]
    evaluation --> inference
    benchmark --> inference
    inference --> model
    model --> registry
    data --> registry
```

Dependencies point one way: `cli` → library → `model`/`data` → `registry`.
The CLI modules only parse arguments; every capability is importable and
tested without a shell. `DeterminismPolicy` (`fast` | `strict`) is one more
strategy, and `Checkpointer.write_run_info` records provenance (commit,
versions, data fingerprints, command) on rank 0 only, through the same Null
Object as checkpoints.

## 6. Extending (examples)

| You want… | You add… | You change… |
|---|---|---|
| A ViT patch tokenizer | `class PatchVisualTokenizer(VisualTokenizer)` + `@VISUAL_TOKENIZERS.register("patch")` | `visual_tokenizer: patch` in YAML |
| Beam search | `class BeamSearchGenerator(Generator)` | `--generator beam` |
| TensorBoard | `class TensorBoardLogger(Logger)` | `loggers: [console, tensorboard]` |
| Early stopping | `class EarlyStopping(PeriodicCallback)` | `build_callbacks` |
| A new ablation | a YAML with `extends: baseline.yaml` overriding one key | nothing |
