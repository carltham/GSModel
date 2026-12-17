# llama2.c

How it is built. What it does: [architecture](../../architecture/llama2.c/README.md).

Source: [../../originals/llama2.c/](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb), by Andrej Karpathy. MIT.

Inference for Llama 2 models in one C file, with no dependencies. Training is in Python (PyTorch); `export.py` writes the weights to a flat binary file that `run.c` reads. It is the smallest complete LLM in the samples, and the template for GSModel.

## Files

| File | What |
|---|---|
| [run.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c) | Inference: loading, forward pass, tokenizer, sampler, CLI. 973 lines. |
| [runq.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/runq.c) | The same with int8-quantized weights. |
| [model.py](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/model.py), [train.py](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/train.py) | The model and training loop in PyTorch. |
| [export.py](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/export.py) | Writes PyTorch or Meta weights into the `.bin` format. |
| [tokenizer.py](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.py) | Writes `tokenizer.bin` from a SentencePiece model. |
| [test.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/test.c), [test_all.py](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/test_all.py) | Tests. |

## Data structures

Four structs, all at the top of [run.c](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L19-L75):

- **`Config`:** seven ints: `dim`, `hidden_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `vocab_size`, `seq_len`. It is also the file header.
- **`TransformerWeights`:** pointers into the weight file, one per tensor kind, each covering all layers: token embeddings, two RMSNorm weights, `wq`, `wk`, `wv`, `wo`, the three feed-forward matrices `w1`, `w2`, `w3`, the final norm, and the classifier `wcls`.
- **`RunState`:** the working buffers for one token: `x`, `xb`, `q`, `k`, `v`, `att`, `hb`, `logits`, plus the **KV cache**, keys and values for every layer and every past position.
- **`Transformer`:** the three above, plus the memory-map handle.

## Model file

`Config` (seven int32), then every tensor as raw float32, in a fixed order, with no names. [read_checkpoint](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L142-L162) memory-maps the file, and [memory_map_weights](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L111-L140) sets each pointer at its offset. A negative `vocab_size` means the classifier has its own weights rather than sharing the embedding table.

## Flow

1. [build_transformer](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L164): map the weights; [malloc_run_state](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L77): allocate the buffers.
2. [build_tokenizer](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L385) and [encode](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L452): the prompt to token ids, with BPE using merge scores.
3. [generate](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L729): for each position, call `forward`, then `sample`, then `decode` and print.

## Heavy lifting

All in [forward](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L231-L363), one token at a time. Per layer:

| Step | Code | Cost |
|---|---|---|
| RMSNorm | [rmsnorm](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L182) | One pass over `dim` |
| Q, K, V projections | 3 × [matmul](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L217) | `dim × dim` each: **heavy** |
| RoPE | inline loop with `cosf`, `sinf`, `powf` | One pass over `dim` |
| Attention | inline: dot product of `q` with every cached key, [softmax](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L197), weighted sum of cached values | Grows with position |
| Output projection | [matmul](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L217) | `dim × dim`: **heavy** |
| Feed-forward (SwiGLU) | 3 × `matmul` with `silu` between | `dim × hidden_dim` each: **heaviest** |
| Residual adds | inline | Trivial |

Then a final RMSNorm and the classifier matmul, `dim × vocab_size`.

`matmul` is the program. It is ten lines: for each output row, a dot product of the weight row with the input vector. The author's comment: "by far the most amount of time is spent inside this little function".

## Speed

- **OpenMP:** `#pragma omp parallel for` over output rows in `matmul`, and over heads in attention. That is the only parallelism.
- **Memory-mapping:** the weights are not read into memory; the OS pages them in.
- **KV cache:** each token's keys and values are stored, so earlier tokens are never recomputed.
- **runq.c:** weights stored as int8 in groups (`GS`), each group with one float scale. The input is quantized too, so the dot product runs in integers. A quarter of the memory, and faster.

## Sampling

[sample](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L691): greedy when the temperature is 0; otherwise divide by the temperature, softmax, then either sample from all tokens or with top-p. Random numbers come from a xorshift generator, [random_f32](https://github.com/karpathy/llama2.c/blob/350e04fe35433e6d2941dce5a1f53308f87058eb/run.c#L687), so runs are reproducible from a seed.

## For REeX+

Needs only: float arrays, `exp`, `sqrt`, `sin`, `cos`, `pow`, reading a binary file, a random generator, and basic strings for the tokenizer. All four core REeX+ additions, nothing more.

Mapping to REeX+:

- `Config`, `Weights`, `RunState`, `Transformer`, `Tokenizer` and `Sampler` become classes, created through factories.
- Pointer offsets (`w->wq + l*dim*dim`) become an offset argument: `matmul(out, x, wq, offset, n, d)`, or a view object over a `FloatArray`.
- Without OpenMP it runs single-threaded, which is correct but slower. Threads can come later.
- Memory-mapping is not needed for small models: read the file into one `FloatArray`.
