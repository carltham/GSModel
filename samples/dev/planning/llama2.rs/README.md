# llama2.rs

How it is built. What it does: [architecture](../../architecture/llama2.rs/README.md).

Source: [../../originals/llama2.rs/](https://github.com/srush/llama2.rs/tree/2ca8f3dc0d4aa945a29700271883af72d9043ef1), by Sasha Rush (srush). MIT.

Llama 2 inference on the CPU in Rust, started as a port of [llama2.c](../llama2.c/README.md). It adds 4-bit GPTQ quantization, SIMD, memory-mapping and batched prompt processing, and runs Llama 2 70B at about 1 token per second on a desktop CPU.

## Files

| File | What |
|---|---|
| [src/main.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/main.rs) | CLI. |
| [src/constants.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/constants.rs) | Model sizes as **compile-time constants**, chosen by Cargo features (`7B`, `13B`, `70B`, `group_64`, `quantized`). |
| [src/model.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/model.rs) | `Linear`: a dense float32 matrix with `matvec`; `TransformerWeights`. |
| [src/gptq.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/gptq.rs) | `QLinear`: a 4-bit GPTQ matrix with a SIMD `matvec`. |
| [src/models.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs) | The forward pass and its small operations. |
| [src/inference.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/inference.rs) | `prefill` (the whole prompt in batches) and `generate`. |
| [src/tokenizer.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/tokenizer.rs), [src/util.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/util.rs) | Tokenizer and file reading. |
| [src/gptq_cuda.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/gptq_cuda.rs), [src/kernel.py](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/kernel.py), `gptq.ptx` | An optional GPU path: a Triton kernel compiled to PTX. |
| [export.py](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/export.py) | Exports Hugging Face GPTQ models. |

Dependencies: `rayon` (threads), `memmap2`, `clap` (CLI), and optionally `pyo3` and `cust`. None of them does maths.

## Data structures

- **Fixed-size arrays everywhere:** `Linear<IN, OUT>` holds `[[f32; IN]; OUT]`, and `rmsnorm` takes `&[f32; DIM]`. The sizes are constants, so the compiler checks every shape and can unroll loops. The price: one build per model size.
- **`QLinear<IN, OUT, GROUPS, …>`** ([gptq.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/gptq.rs#L69)): packed 4-bit weights in `i32`s (8 per `i32`), a scale and zero-point per group, and `g_index` for GPTQ's reordering of input channels.
- **`RunState`** ([models.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L29)): buffers and the KV cache.

## Heavy lifting

- **[Linear::matvec](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/model.rs#L22):** for each output row in parallel (`rayon`'s `par_iter_mut`), a dot product with the input. The same as llama2.c's `matmul`.
- **[QLinear::matvec](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/gptq.rs#L94):** for each group, unpack eight 4-bit values from each `i32` with shifts and masks in SIMD vectors (`i32x8`, `f32x8`), subtract the zero-point, scale, and multiply-add with the input.
- **[models.rs](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs):** [rmsnorm](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L53), [softmax](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L68), [dot](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L83), [silu](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L92), [rope](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L100), [multihead_attention](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L131), [transformer](https://github.com/srush/llama2.rs/blob/2ca8f3dc0d4aa945a29700271883af72d9043ef1/src/models.rs#L178), the layer loop.

## Speed

- 4-bit GPTQ: about 8 times less memory than float32.
- Portable SIMD (`std::simd`, which needs Rust nightly).
- `rayon` for threads; memory-mapping, so even 70B loads instantly.
- Batched prefill: the prompt goes through `B` tokens at a time.

## For REeX+

- **Compile-time sizes** are worth considering: fixed array sizes catch shape errors at compile time. But REeX+ would need constants in types, and one build per model, which is against KISS. Runtime sizes with checks are simpler.
- **Unpacking 4-bit weights** needs integer bit operations (`>>`, `&`) and an int32 array.
- It shows that SIMD can be written portably, as vector types (`f32x8`), not per-CPU intrinsics. A REeX+ vector type could compile to gcc's vector extensions in the generated C.
