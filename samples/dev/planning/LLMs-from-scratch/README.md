# LLMs-from-scratch

How it is built. What it does: [architecture](../../architecture/LLMs-from-scratch/README.md).

Source: [../../originals/LLMs-from-scratch/LLMs-from-scratch/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58), by Sebastian Raschka. Apache-2.0. The code for the book *Build a Large Language Model (From Scratch)*.

A GPT-2-style model, built up chapter by chapter in Python and PyTorch, and then pretrained, loaded with OpenAI's weights, and fine-tuned. It is the clearest explanation of the maths in the samples. **The heavy lifting is not in its own code:** every matrix multiply, softmax and gradient is a PyTorch call. Read it to understand *what* to compute, and the other samples for *how*.

## Layout

| Folder | What |
|---|---|
| [ch02/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/ch02) | Text to tokens: a simple tokenizer, BPE with `tiktoken`, a data loader with sliding windows. `05_bpe-from-scratch` writes BPE by hand. |
| [ch03/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/ch03) | Attention, step by step: simple, with trainable weights, causal mask, multi-head. |
| [ch04/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/ch04) | The GPT model: LayerNorm, GELU, feed-forward, transformer block, generation. Bonus folders: KV cache, GQA, MLA, sliding-window attention, mixture of experts. |
| [ch05/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/ch05) | Pretraining: loss, training loop, decoding with temperature and top-k, loading GPT-2's weights. Bonus folders: converting GPT to Llama, Qwen3, Gemma3, OLMo3, and other model families. |
| [ch06/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/ch06) | Fine-tuning for classification (spam). |
| [ch07/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/ch07) | Instruction fine-tuning, and evaluation. |
| [appendix-A/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/appendix-A) | PyTorch basics, and training on several GPUs (DDP). |
| [appendix-D/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/appendix-D), [appendix-E/](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/appendix-E) | Training extras (warm-up, cosine decay, gradient clipping); LoRA. |

Each chapter has a notebook (`ch0X.ipynb`) and, from chapter 4, plain `.py` files with the code so far.

## The model

[ch04/01_main-chapter-code/gpt.py](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py):

| Class | Line | What |
|---|---|---|
| `MultiHeadAttention` | [55](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L55) | Q, K, V projections ([64–67](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L64-L67)), scores `Q·Kᵀ` ([90](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L90)), causal mask ([96](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L96)), scaled softmax ([98](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L98)), weighted values ([102](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L102)). |
| `LayerNorm` | [114](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L114) | Mean, variance, normalize, scale and shift ([122–124](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L122-L124)). |
| `GELU` | [128](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L128) | The tanh approximation ([133](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L133)). |
| `FeedForward` | [139](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L139) | Linear to 4 × width, GELU, linear back ([143–145](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L143-L145)). |
| `TransformerBlock` | [152](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L152) | Norm, attention, residual; norm, feed-forward, residual. |
| `GPTModel` | [185](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L185) | Token and position embeddings ([188–189](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L188-L189)), the blocks, final norm, output head ([196](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch04/01_main-chapter-code/gpt.py#L196)). |

The configuration `GPT_CONFIG_124M`: vocabulary 50257, context 1024, width 768, 12 heads, 12 layers.

## Training

[ch05/01_main-chapter-code/gpt_train.py](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch05/01_main-chapter-code/gpt_train.py): cross-entropy loss ([31](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch05/01_main-chapter-code/gpt_train.py#L31)), then `zero_grad`, `loss.backward()`, `optimizer.step()` ([87–90](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch05/01_main-chapter-code/gpt_train.py#L87-L90)) with AdamW. [gpt_download.py](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/ch05/01_main-chapter-code/gpt_download.py) fetches OpenAI's GPT-2 weights, and `load_weights_into_gpt` copies them into the model.

## Where the heavy lifting really is

| Here | Done by | Written out in |
|---|---|---|
| `nn.Linear`, `@` | PyTorch, then BLAS or cuBLAS | [llama2.c](../llama2.c/README.md) `matmul`, [llm.c](../llm.c/README.md) `matmul_forward` |
| `torch.softmax` | PyTorch kernel | llama2.c `softmax` |
| `loss.backward()` | PyTorch autograd | [micrograd](../micrograd/README.md) (the idea), llm.c `gpt2_backward` (for GPT-2) |
| `AdamW.step()` | PyTorch | llm.c `gpt2_update` |
| `tiktoken` | Rust library | [minbpe](../minbpe/README.md) |

## For REeX+

- The **specification** for GSModel's model: each class above becomes a REeX+ class with a `forward` method over `FloatArray`s.
- The **training path** until REeX+ can train: train or fine-tune here, on the RTX 3060, and export the weights to a flat binary file for GSModel to read, as llama2.c's `export.py` does.
- Its test results ([TEST-RESULTS.md](TEST-RESULTS.md)) and small configurations give reference outputs to check a REeX+ implementation against.
