# llama3.java

How it is built. What it does: [architecture](../../architecture/llama3.java/README.md).

Source: [../../originals/llama3.java/](https://github.com/mukel/llama3.java/tree/a7eafe1e7ebb1490aa2f908c2723166f040d075f), by Alfonso Peterssen (mukel). MIT.

Inference for Llama 3, 3.1 and 3.2 in one Java file, with no dependencies. It reads GGUF files, the llama.cpp format, so it runs published quantized models. It is the closest sample to REeX+'s style: object-oriented, with an abstract tensor class and one subclass per weight format.

## Files

| File | What |
|---|---|
| [Llama3.java](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java) | Everything: GGUF reader, model, tensors, tokenizer, sampler, chat. 3425 lines. |
| [Makefile](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Makefile) | Builds a jar, or a native binary with GraalVM. |

## Classes

| Class | Line | What |
|---|---|---|
| `Llama3` | [57](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L57) | Main: options, interactive chat, one-shot run. |
| `GGUF` | [288](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L288) | Reads the GGUF header: metadata keys and values, and a list of tensors with name, shape, type and offset. |
| `ModelLoader` | [789](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L789) | Builds the configuration, tokenizer and weights from the GGUF data. |
| `Llama` (record) | [944](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L944) | Configuration, tokenizer and weights; the `State` buffers; [forward](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1086). |
| `Tokenizer` | [1329](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1329) | Tiktoken-style BPE with the regex split, as in [minbpe](../minbpe/README.md). |
| `Parallel` | [1574](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1574) | `parallelFor`, using Java parallel streams. |
| `GGMLType` | [1599](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1599) | The weight formats: size in bytes and block size. |
| `FloatTensor` (abstract) | [1692](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1692) | The tensor interface: `getFloat`, `setFloat`, `dot`, `matmul`, `softmaxInPlace`, `addInPlace`, … |
| `Q4_0FloatTensor`, `Q4_1…`, `Q4_K…`, `Q5_K…`, `Q6_K…`, `Q8_0…`, `BF16…`, `F16…`, `F32…` | [1966](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1966)–[3002](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L3002) | One subclass per GGUF format, reading directly from the memory-mapped file. |
| `ArrayFloatTensor` | [3067](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L3067) | A plain `float[]`, for working buffers. |
| `RoPE` | [3115](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L3115) | Precomputed rotation tables. |
| `Sampler`, `CategoricalSampler`, `ToppSampler` | [3174](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L3174) | Choosing the next token. |
| `ChatFormat` | [3289](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L3289) | Llama 3's chat template, with special tokens. |

## Heavy lifting

**`matmul`** ([FloatTensor](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1827)) is one line: for each output row, in parallel, `out[i] = this.dot(row i, x)`.

**`dot`** is where the formats differ, and **polymorphism** chooses it. Each subclass overrides `dot` to unpack its own format. For example [Q4_0FloatTensor.dot](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L2014) reads a float16 scale per block of 32, unpacks two 4-bit weights per byte, subtracts 8, and multiplies. If the Java Vector API is available, it uses SIMD (`FloatVector`); otherwise it falls back to `scalarDot`.

**`forward`** ([1086](https://github.com/mukel/llama3.java/blob/a7eafe1e7ebb1490aa2f908c2723166f040d075f/Llama3.java#L1086)) is the same layer sequence as [llama2.c](../llama2.c/README.md) (RMSNorm, Q/K/V, RoPE, attention with KV cache, SwiGLU), but it takes a **batch of tokens**: the whole prompt goes through at once, which is faster than one token at a time.

## Speed

- Memory-mapped GGUF: weights stay in the file's pages, quantized.
- Parallel streams over output rows.
- The Vector API for SIMD.
- GraalVM native image (the `AOT` class): compiles ahead of time to a native binary, preloading the model.

## For REeX+

This is the architecture to copy for GSModel's object model:

- An **interface or abstract class `Tensor`** with `get(i)`, `set(i, v)`, `dot(offset, other, otherOffset, size)` and `matmul(...)`.
- A **`F32Tensor`** subclass first, backed by a REeX+ `FloatArray`. Quantized subclasses later, each with its own `dot`, without changing the model code.
- **Records** become small classes with factories.
- `Parallel.parallelFor` becomes a REeX+ parallel loop later; single-threaded until then.

What REeX+ needs beyond the core: bit operations, 8-bit and 16-bit reads (`readByte`, `readShort`, `readFloat16`) for quantized formats, a map for GGUF metadata, and memory-mapping for large files.
