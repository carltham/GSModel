# ggml

How it is built. What it does: [architecture](../../architecture/ggml/README.md).

Source: [../../originals/ggml/](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942), by Georgi Gerganov and contributors. MIT.

The tensor library under llama.cpp and whisper.cpp. A program describes its calculation as a graph of tensor operations; ggml then runs the graph on a CPU or a GPU. It is large (about 40,000 lines in the core alone), and the most complete production example of LLM kernels in the samples.

## Files

| Path | What |
|---|---|
| [include/ggml.h](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/ggml.h) | The public API: the tensor struct, every operation, graph building. |
| [src/ggml.c](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml.c) | Builds tensors and graphs; does no maths itself. |
| [src/ggml-cpu/](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu) | The CPU backend: [ggml-cpu.c](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/ggml-cpu.c) (graph runner, threads, matmul), [ops.cpp](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/ops.cpp) (every other operation), [vec.h](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/vec.h) (SIMD vector loops), [quants.c](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/quants.c) (quantized dot products), `arch/` (per-CPU: x86, ARM, RISC-V, …). |
| [src/ggml-quants.c](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-quants.c), [src/ggml-common.h](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-common.h) | Quantization formats and conversion. |
| [src/ggml-backend.cpp](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-backend.cpp), [src/ggml-alloc.c](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-alloc.c) | Backends (CPU, CUDA, Metal, Vulkan, …) and memory planning. |
| `src/ggml-cuda/`, `src/ggml-metal/`, `src/ggml-vulkan/`, … | One folder per GPU backend. |
| [include/gguf.h](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/gguf.h) | GGUF, the model file format. |
| [examples/simple/](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942/examples/simple), [examples/gpt-2/](https://github.com/ggml-org/ggml/tree/1b7fc2e968acd728a254926a97e673ce375e0942/examples/gpt-2) | A matrix multiply, and a full GPT-2. |

## Data structures

**`ggml_tensor`** ([ggml.h](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/ggml.h#L521-L553)):

- `type`: float32, float16, or one of many quantized formats.
- `ne[4]`: the number of elements in each of up to 4 dimensions; `nb[4]`: the stride in bytes for each.
- `op`, `op_params`, `src[]`: the operation that makes this tensor, and its inputs. A tensor is a node in the graph.
- `view_src`, `view_offs`: a view into another tensor's memory, without a copy.
- `data`: the numbers.

**`ggml_context`:** one memory block from which tensors are allocated ([ggml_init](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/ggml.h#L658)). Freeing the context frees everything at once.

**`ggml_cgraph`:** the list of nodes in execution order.

## Flow

1. Create a context; create weight tensors and load their data, usually from a GGUF file.
2. Build the graph with calls that **compute nothing yet**: `ggml_mul_mat`, `ggml_add`, `ggml_rms_norm`, `ggml_rope`, `ggml_soft_max`, … ([ggml.h](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/ggml.h#L1340)).
3. [ggml_build_forward_expand](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/ggml.h#L2783): sort the graph from the result back to the inputs.
4. Run the graph on a backend; for the CPU, a pool of threads splits each operation.
5. For training: [ggml_build_backward_expand](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/include/ggml.h#L2793) adds the gradient nodes, and `ggml-opt` runs an optimizer.

## Heavy lifting

- **Matrix multiply:** [ggml_compute_forward_mul_mat](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/ggml-cpu.c#L1361). It splits the output rows among threads; if the weights are quantized, it quantizes the input to a matching format and uses an integer dot product.
- **Dot products:** [ggml_vec_dot_f32](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/vec.h#L70) and its float16 and quantized versions, written with SIMD for AVX, AVX2, AVX-512, ARM NEON, and others, with a plain C fallback.
- **Quantization blocks**, for example [block_q4_0](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-common.h#L201) and [block_q8_0](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-common.h#L258): 32 weights stored as 4 or 8 bits each, plus one float16 scale per block. The K-quants (`q4_K`, `q6_K`, …) add nested scales for better quality.
- **Other operations** (norms, softmax, RoPE, attention, …): [ops.cpp](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-cpu/ops.cpp).

## Speed

- SIMD in every inner loop, chosen per CPU.
- Quantized weights: 4 bits instead of 32 means 8 times less memory to read, and reading memory is the real limit when generating text.
- Threads: one pool, each operation split by rows.
- Planned memory: `ggml-alloc` reuses buffers between nodes that are never alive at the same time.
- GPU backends with the same graph.

## For REeX+

ggml is the design to grow towards, not to start with:

- Its **build a graph, then run it** model needs tensors as objects that reference their inputs, as in [micrograd](../micrograd/README.md).
- Its **contexts** are close to REeX's memory manager: allocate everything from one place, free it together.
- Its **quantization** needs bit operations (`&`, `>>`, `|`) and 8-bit and 16-bit types, which REeX does not have.
- Its **SIMD** needs either compiler auto-vectorization of simple loops (gcc does this at `-O3` for plain loops over float arrays) or explicit vector types.

GSModel can read GGUF files later, to run models that others have published; [llama3.java](../llama3.java/README.md) shows a GGUF reader in one class.
