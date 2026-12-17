# llm.c

How it is built. What it does: [architecture](../../architecture/llm.c/README.md).

Source: [../../originals/llm.c/](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a), by Andrej Karpathy. MIT.

Trains GPT-2 in plain C (CPU) and CUDA (GPU), with no PyTorch. Every forward operation has a hand-written backward operation, and the AdamW optimizer is written out too. It is the reference for training in REeX+ later.

## Files

| File | What |
|---|---|
| [train_gpt2.c](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c) | CPU training: every layer, forward and backward, AdamW, the training loop. 1182 lines. Start here. |
| [train_gpt2.cu](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.cu) | GPU training: mixed precision, multi-GPU. The kernels are in `llmc/`. |
| [train_gpt2_fp32.cu](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2_fp32.cu) | GPU training in float32 only: simpler. |
| [llmc/](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc) | CUDA kernels (`matmul.cuh`, `attention.cuh`, `layernorm.cuh`, `adamw.cuh`, …) and C helpers (`dataloader.h`, `tokenizer.h`, `sampler.h`). |
| [dev/cuda/](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a/dev/cuda) | Each kernel alone, in several versions from naive to fast, with benchmarks. |
| [dev/data/](https://github.com/karpathy/llm.c/tree/f1e2ace651495b74ae22d45d1723443fd00ecd3a/dev/data) | Python scripts that tokenize datasets (TinyShakespeare, TinyStories, FineWeb) into `.bin` token files. |
| [train_gpt2.py](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.py) | The PyTorch reference: writes the starting weights and checks the C results. |
| [test_gpt2.c](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/test_gpt2.c) | Compares C activations and gradients with PyTorch's. |

## Data structures

In [train_gpt2.c](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L526-L706):

- **`GPT2Config`:** `max_seq_len`, `vocab_size`, `padded_vocab_size`, `num_layers`, `num_heads`, `channels`.
- **`ParameterTensors`:** 16 pointers (embeddings, LayerNorm, QKV, attention projection, feed-forward, final LayerNorm), all into **one** allocation, `params_memory`.
- **`ActivationTensors`:** 23 pointers to every intermediate result of the forward pass, kept for the backward pass, again in one allocation.
- **`GPT2`:** the parameters, their gradients (same layout), the AdamW moments `m` and `v` (same layout), the activations and their gradients, and the current batch.

One flat block per kind makes the optimizer a single loop over all parameters.

## Flow

[main](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L1077):

1. [gpt2_build_from_checkpoint](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L707): read `gpt2_124M.bin`, written by `train_gpt2.py`.
2. A data loader reads batches of `B × T` tokens from a `.bin` token file.
3. Each step: [gpt2_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L765) with targets gives the loss; [gpt2_zero_grad](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L893); [gpt2_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L898); [gpt2_update](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L1007) applies AdamW.
4. Every few steps: measure the validation loss, and generate a sample text.

## Heavy lifting

Each layer is a pair of functions, forward and backward:

| Layer | Forward | Backward |
|---|---|---|
| Token and position embedding | [encoder_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L35) | [encoder_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L60) |
| LayerNorm | [layernorm_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L78) | [layernorm_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L120) |
| Matrix multiply | [matmul_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L184) | [matmul_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L231) |
| Attention | [attention_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L271) | [attention_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L347) |
| GELU | [gelu_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L408) | [gelu_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L422) |
| Residual | [residual_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L436) | [residual_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L442) |
| Softmax and cross-entropy loss | [softmax_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L449), [crossentropy_forward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L486) | [crossentropy_softmax_backward](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/train_gpt2.c#L502) |

`gpt2_backward` calls the backward functions in exactly the reverse order of the forward pass. This is what PyTorch's `loss.backward()` does automatically.

Most time goes to `matmul_forward` and `matmul_backward`. The backward computes two products, the gradient for the input and the gradient for the weights, so a backward pass costs about twice the forward pass.

Unlike llama2.c, training processes a whole batch of `B × T` positions at once, so the matmuls are matrix × matrix, not matrix × vector.

## Speed

- **CPU:** OpenMP over batch and time, or over output channels. `matmul_forward` unrolls its loops so values stay in registers; `matmul_forward_naive` shows the simple version.
- **GPU:** cuBLAS for matmuls, cuDNN or custom kernels for attention, fused kernels (for example the classifier and the loss in one), bfloat16, and NCCL across GPUs.
- **dev/cuda/:** every kernel in several versions, each faster than the last: a course in GPU optimization.

## For REeX+

The CPU version needs what llama2.c needs, plus:

- Several large float arrays of the same size: parameters, gradients, `m`, `v`, activations. 124M parameters × 4 arrays × 4 bytes is about 2 GB, plus activations. Too much for a small Raspberry Pi; fine for small models.
- `tanh` for GELU, and `log` for the loss.
- Reading `int` token files: an int array, or reading int32 values from a byte file.

Training a model in REeX+ on the CPU is possible with this design, but slow. Real speed needs threads first, then a GPU binding.
