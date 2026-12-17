# calm

What it does. How it is built: [planning](../../planning/calm/README.md).

Runs many decoder-only model families (Llama, Mistral, Mixtral, Qwen2, Gemma, Phi3, and others) as fast as the hardware allows, with as little code as possible. It started from [llama2.c](../llama2.c/README.md) and generalizes it by configuration.

## Things

- **Configuration:** sizes, plus switches for the differences between families: norm kind, activation kind, query/key/value bias, value clipping, how much of each head is rotated, head size, number of experts.
- **Weights:** as in llama2.c, in one of three storage formats:
  - **16-bit floats.**
  - **8-bit floats:** half the size, slightly worse quality.
  - **4-bit grouped floats:** 8 weights share one scale; a quarter of the 16-bit size.
- **KV cache:** stored in 16 bits, or 8 bits for long contexts.
- **Experts:** in mixture-of-experts models, several feed-forward blocks per layer, and a small gate that picks which to use.
- **Tokenizer, sampler:** as in llama2.c.

## Steps

1. Read the model file; build the configuration and weights; choose the dot product for the weight format.
2. Encode the prompt.
3. For each position, the forward pass of llama2.c, with the family's switches applied. In a mixture-of-experts model, the gate scores every expert, and only the top few run, their outputs mixed by the gate's weights.
4. Choose the next token; repeat.
5. Optional: measure how well the model predicts a given text (perplexity).

## Rules

- The same model runs on three kinds of hardware; each has its own forward pass.
- The weight format is fixed when the model is converted; the forward pass is the same for every format, except the dot product.
- Speed is measured against the "speed of light": the time to read every weight once.
- Every family is one configuration of the same layer, never a separate code path.
