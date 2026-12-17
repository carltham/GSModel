# calm

How it is built. What it does: [architecture](../../architecture/calm/README.md).

Source: [../../originals/calm/](https://github.com/zeux/calm/tree/cab0b7b44965e7deeb12a6a188b7d64ce224498e), by Arseny Kapoulkine (zeux). MIT.

Fast LLM inference with no dependencies, aiming at the highest single-GPU speed, while staying small. It started from [llama2.c](../llama2.c/README.md) and supports many model families: Llama, Mistral, Mixtral, Qwen2, Gemma, Phi3, and others. The same model runs on the CPU, on NVIDIA GPUs with CUDA, and on Apple GPUs with Metal.

## Files

| File | What |
|---|---|
| [src/run.c](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/run.c) | Main: reads the model, builds the configuration and tokenizer, generates, chats. |
| [src/model.h](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/model.h) | `Config`, `Weights`, `RunState`, `Transformer`. |
| [src/infer.c](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c) | The CPU forward pass. 472 lines. |
| [src/infer.cu](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.cu), [src/helpers.cuh](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/helpers.cuh) | The CUDA forward pass. |
| [src/infer.m](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.m), [src/infer.metal](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.metal) | The Metal forward pass: host code and shaders. |
| [src/tensors.c](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/tensors.c) | Reads the `.calm` file (safetensors-like): a JSON header with tensor names, types and offsets. |
| [src/tokenizer.c](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/tokenizer.c), [src/sampler.c](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/sampler.c) | BPE tokenizer and sampler. |
| [tools/convert.py](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/tools/convert.py) | Converts Hugging Face models, quantizing to fp16, fp8 or gf4. |

## Architecture

The same structure as llama2.c, generalized by configuration:

- Normalization: RMSNorm or LayerNorm ([rmsnorm](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L183) has an `ln` flag).
- Activation: SiLU or GELU.
- Optional QKV bias, QKV clipping, partial RoPE ([rope](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L223)), separate head dimension.
- **Mixture of experts** ([moe_gate](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L277)): a small gate picks the top-k feed-forward "experts" per token, and only those run.

## Heavy lifting

**[matmul](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L209)** is llama2.c's loop, with one change: the dot product is a **function pointer**, chosen by weight format:

- [dotprod_fp16](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L44): 16-bit floats.
- [dotprod_fp8](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L72): 8-bit floats (e5m2): half the memory of fp16, about 0.5% worse perplexity.
- [dotprod_gf4](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L100): calm's own 4-bit format: 8 weights in 32 bits, a 3-bit value each, plus one fp8 scale per group.

Each has an AVX2 version using intrinsics, and a plain C fallback.

**[attn](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.c#L238):** attention over a KV cache stored as fp16, or fp8 for long contexts.

**CUDA:** [kernel_forward](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/src/infer.cu#L405) is one large cooperative kernel per layer, so the GPU does not wait between small kernel launches.

## Speed

- Weights stored in 8 or 4 bits: generating text is limited by memory bandwidth, so fewer bytes per weight means more tokens per second.
- Fused GPU kernels, and a KV cache in fp16 or fp8.
- `tools/sol.ipynb` computes the "speed of light", the bandwidth limit, to compare against.

The [README](https://github.com/zeux/calm/blob/cab0b7b44965e7deeb12a6a188b7d64ce224498e/README.md) has benchmarks per GPU and format.

## For REeX+

What it adds over llama2.c is mostly the **design for several formats and backends**:

- One dot-product function per format, chosen once: in REeX+ that is an interface `DotProduct` with one class per format, or a `Tensor` subclass per format as in [llama3.java](../llama3.java/README.md).
- One forward-pass implementation per backend (CPU, CUDA, Metal) behind the same model: in REeX+, drivers.

REeX's own split already fits this: the program (the model) is the same everywhere, and the platform-specific part (CPU SIMD, CUDA, Metal) is a driver. Needed in REeX+: bit operations and 8-bit types for fp8 and gf4, and a way to call C or GPU code from a driver.
