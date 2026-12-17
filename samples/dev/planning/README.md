# Planning

How each sample is built, against [its architecture](../architecture/README.md): languages, files, where the heavy lifting is in the code, how it is made fast, and what REeX+ needs to do the same.

## The samples

| Sample | Language | Heavy lifting in its own code | Fast through |
|---|---|---|---|
| [llama2.c](llama2.c/README.md) | C | Yes: plain loops | OpenMP threads; int8 variant |
| [llm.c](llm.c/README.md) | C, CUDA | Yes: forward, backward and AdamW by hand | OpenMP; cuBLAS, cuDNN, fused kernels, bfloat16, NCCL |
| [micrograd](micrograd/README.md) | Python | Yes: scalar autograd | Not at all, on purpose |
| [minbpe](minbpe/README.md) | Python | Yes: train, encode, decode | Not at all, on purpose |
| [ggml](ggml/README.md) | C, C++ | Yes: SIMD and quantized kernels | SIMD per CPU, quantization, thread pool, GPU backends |
| [llama3.java](llama3.java/README.md) | Java | Yes: OO tensor classes | Vector API, parallel streams, memory-mapping, GraalVM |
| [calm](calm/README.md) | C, CUDA, Metal | Yes: CPU, CUDA and Metal kernels | fp8 and 4-bit weights, AVX2, cooperative CUDA kernel |
| [yalm](yalm/README.md) | C++, CUDA | Yes: CPU and CUDA kernels | OpenMP, AVX2 fp16, warp-level CUDA, CUDA graphs |
| [flash-attention-minimal](flash-attention-minimal/README.md) | CUDA | Yes: one CUDA kernel | Shared memory, tiling |
| [llama2.rs](llama2.rs/README.md) | Rust | Yes: plain and 4-bit kernels | `std::simd`, rayon, GPTQ 4-bit, memory-mapping |
| [LLMs-from-scratch](LLMs-from-scratch/README.md) | Python | No: PyTorch does it | PyTorch, on GPU |

## Read in this order

1. [llama2.c](llama2.c/README.md): the whole inference path in about 1000 lines. GSModel's template.
2. [llama3.java](llama3.java/README.md): the same, object-oriented: a tensor class with one subclass per weight format.
3. [minbpe](minbpe/README.md): the tokenizer.
4. [micrograd](micrograd/README.md), then [llm.c](llm.c/README.md): training without a framework.
5. [calm](calm/README.md), [yalm](yalm/README.md), [llama2.rs](llama2.rs/README.md), [ggml](ggml/README.md): speed: quantization, SIMD and threads.
6. [flash-attention-minimal](flash-attention-minimal/README.md): attention on a GPU.
7. [LLMs-from-scratch](LLMs-from-scratch/README.md): the maths explained, in PyTorch.

## What REeX+ needs, by sample

| Need | Samples that need it |
|---|---|
| Float arrays | All |
| `exp`, `sqrt`, `sin`, `cos`, `pow` | All |
| Reading a binary file | All but micrograd and minbpe |
| Random numbers | All that sample tokens |
| Strings, byte arrays, maps | minbpe, every tokenizer |
| Memory-mapping a file | Large models: all fast samples |
| Bit operations, 8-bit and 16-bit types | Quantized weights: ggml, calm, yalm, llama3.java, llama2.rs |
| Threads (parallel for) | All fast samples |
| SIMD | ggml, calm, yalm, llama3.java, llama2.rs |
| GPU (CUDA or Metal) | llm.c, calm, yalm, flash-attention-minimal |
| Objects with references to each other, and a graph walk | micrograd, ggml |
