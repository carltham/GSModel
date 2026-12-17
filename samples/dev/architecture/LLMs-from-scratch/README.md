# LLMs-from-scratch

What it does. How it is built: [planning](../../planning/LLMs-from-scratch/README.md).

Builds a GPT-2-style model step by step, the code for the book *Build a Large Language Model (From Scratch)*, then pretrains it, loads OpenAI's GPT-2 weights into it, and fine-tunes it for classification and for following instructions. It is the clearest explanation of the model in the samples.

## Things

- **Tokenizer:** GPT-2's byte-pair encoding.
- **Data loader:** cuts a text into overlapping windows, each with its targets, the same window shifted by one token.
- **Configuration (124M):** vocabulary 50,257; context 1,024; width 768; 12 heads; 12 layers; dropout; query/key/value bias.
- **Multi-head attention:** query, key and value projections; scores; causal mask; scaled softmax; weighted values; output projection.
- **Layer norm:** mean, variance, normalize, scale and shift.
- **GELU:** the activation.
- **Feed-forward:** widen to 4 × width, GELU, narrow back.
- **Transformer block:** norm, attention, add; norm, feed-forward, add.
- **GPT model:** token and position embeddings, the blocks, final norm, output matrix.

## Steps

The book's order:

1. Text to tokens to windows.
2. Attention: simple, then with learned weights, then causal, then multi-head.
3. The model: norm, activation, feed-forward, block, full model, generation.
4. Pretraining: loss, training loop, temperature and top-k decoding; loading GPT-2's weights.
5. Fine-tuning for classification: replace the output with a few classes.
6. Fine-tuning for instructions: instruction and answer pairs; evaluation.

Extras: KV cache, grouped-query and other attention variants, mixture of experts, converting GPT to Llama and other families, learning-rate schedules, LoRA.

## Rules

- Each step builds on the previous one and can be run and checked alone.
- The model matches GPT-2's shapes exactly, so OpenAI's weights load into it.
- It explains *what* to compute; the arithmetic itself is left to a library (see [planning](../../planning/LLMs-from-scratch/README.md)).
