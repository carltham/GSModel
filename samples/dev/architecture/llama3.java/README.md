# llama3.java

What it does. How it is built: [planning](../../planning/llama3.java/README.md).

Runs Llama 3 models, including published quantized ones, as a single program with a chat mode. Its design separates **what a tensor does** from **how its numbers are stored**.

## Things

- **Model file:** named settings, a vocabulary with merges, and named tensors with shape, format and position.
- **Configuration:** sizes and settings read from the model file.
- **Tensor:** anything that can give a number at a position, set one, and compute a dot product, a matrix product, a softmax, and other operations over a range.
- **Tensor kinds:** one per storage format: full precision, half precision, and several 4-, 5-, 6- and 8-bit quantized formats. Each reads its own format; each computes its own dot product.
- **Working tensor:** an ordinary array of full-precision numbers, for intermediate results.
- **Weights:** tensors of any kind.
- **State:** working tensors and the KV cache.
- **Tokenizer:** byte-pair encoding with a split pattern and special tokens.
- **Sampler:** chooses the next token: by probability, or by probability within the most likely (top-p).
- **Chat format:** the markers that separate system, user and assistant turns.

## Steps

1. Read the model file: settings, vocabulary, and tensor positions. The weights are not copied; each weight tensor reads from the file where it lies.
2. Build the configuration, tokenizer and weights.
3. Turn the prompt (with chat markers) into tokens.
4. Run **all prompt tokens at once** through the model, filling the cache.
5. Then one token at a time: forward pass (norm, query/key/value, rotation, attention, norm, gated feed-forward, final norm, scores), choose, print.
6. In chat mode, keep the cache between turns.

## Rules

- The model's steps never depend on a weight's format; only each tensor kind's dot product does.
- A matrix product is a dot product per output row, rows in parallel.
- Adding a format means adding one tensor kind, without touching the model.
