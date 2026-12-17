# yalm

How it is built. What it does: [architecture](../../architecture/yalm/README.md).

Source: [../../originals/yalm/](https://github.com/andrewkchan/yalm/tree/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f), by Andrew Chan. MIT.

"Yet Another Language Model": LLM inference in C++ and CUDA from scratch, written as an education in performance engineering. The code is heavily commented, and the author's blog post, [Fast LLM Inference From Scratch](https://andrewkchan.dev/posts/yalm.html), explains each optimization step by step. It runs Mistral, Mixtral and Llama-style models at speeds close to llama.cpp and [calm](../calm/README.md).

## Files

| File | What |
|---|---|
| [src/main.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/main.cpp) | CLI: completion, perplexity and passkey modes; CPU or CUDA. |
| [src/model.h](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/model.h), [src/model.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/model.cpp) | `Config`, `InferenceState`, `Block` (one layer), `Model`; loading. |
| [src/infer.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp) | The CPU forward pass. 521 lines. |
| [src/infer.cu](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cu) | The CUDA forward pass. 1247 lines. |
| [src/codec.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/codec.cpp) | Reads the `.yalm` file: a JSON header and the tensors. |
| [src/tokenizer.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/tokenizer.cpp), [src/sampler.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/sampler.cpp) | Tokenizer and sampler. |
| [src/test.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/test.cpp) | Checks the CPU and CUDA kernels against each other. |
| [convert.py](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/convert.py) | Converts Hugging Face safetensors to `.yalm`, in fp32 or fp16. |
| `vendor/` | `fmt` and `json.hpp`: only for printing and the file header. |

## Data structures

- **`Config`:** model sizes, norm and activation types, RoPE settings, experts.
- **`Block`** ([model.h](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/model.h#L149)): one layer's weights, templated on the weight type (`float` or `f16_t`), with `_block_cpu` and `_block_cuda`.
- **`Model`** ([model.h](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/model.h#L246)): the embedding table, a list of `Block`s, the final norm and the classifier; `forward` picks the device.
- **`InferenceState`:** working buffers and the KV cache, on the CPU or the GPU.

## Heavy lifting

CPU ([infer.cpp](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp)):

| Function | What |
|---|---|
| [matmul (float)](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L48) | The plain loop, with OpenMP. |
| [matmul (f16)](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L63) | AVX2 and F16C: converts 16 fp16 weights to float32 in two vectors, multiplies and adds with FMA, then sums the vector. Every step is commented. |
| [rmsnorm](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L136), [softmax](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L172), [rope](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L202), [attn](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L218) | The small operations. |
| [moe_gate](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L102) | Top-k expert choice for Mixtral. |
| [Block::_block_cpu](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L257) | One layer, in order. |
| [Model::_forward_cpu](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cpp#L477) | Embedding, every block, final norm, classifier. |

CUDA ([infer.cu](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/infer.cu)): a kernel for each of the same steps, captured into a **CUDA graph** (`CudaGraph` in [model.h](https://github.com/andrewkchan/yalm/blob/6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f/src/model.h#L69)), so the whole forward pass launches as one unit.

## Speed

The blog post's path, from slow to fast:

1. Naive CPU, then OpenMP threads, then SIMD fp16 weights.
2. GPU: one thread per output row, then a warp per row with shuffle-based sums, then memory-coalesced loads.
3. Fusing small kernels, and CUDA graphs to cut launch overhead.
4. Long contexts: attention becomes the bottleneck, with a sliding-window option (`-T`).

## For REeX+

- Best read **with its blog post**: it explains *why* each optimization works, which matters more than the code when writing REeX+'s own kernels.
- `Block` as one object per layer is a clean OO shape for GSModel: `Model` holds a list of `Block` objects, each with its own `forward`.
- Templates over weight type: in REeX+, a `Tensor` interface with one class per format.
- Its **CPU/CUDA test** (`test.cpp`) is a good pattern: every fast kernel is checked against a simple one.
