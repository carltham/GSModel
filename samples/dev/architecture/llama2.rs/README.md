# llama2.rs

What it does. How it is built: [planning](../../planning/llama2.rs/README.md).

Runs Llama 2 models, up to the largest (70B), on an ordinary processor. It started as a port of [llama2.c](../llama2.c/README.md) and adds 4-bit weights, prompt batches, and model sizes fixed in advance.

## Things

- **Model sizes:** fixed before the program is built; one build per model size.
- **Linear:** a full-precision matrix that multiplies a vector.
- **Quantized linear:** a matrix stored as 4-bit numbers, 8 to a word, in groups; each group with a scale and a zero point; plus a reordering of the input, from the quantization method (GPTQ).
- **Weights:** linears or quantized linears, per layer.
- **Run state:** working vectors and the KV cache.
- **Tokenizer, sampler:** as in llama2.c.

## Steps

1. Map the model file; check its sizes against the fixed sizes.
2. **Prefill:** run the prompt through the model several positions at a time.
3. **Generate:** one position at a time, as in llama2.c; choose; repeat.

Quantized matrix times vector, per group: reorder the input; unpack eight 4-bit values from each word; subtract the zero point; multiply by the scale; multiply-add with the input.

## Rules

- A shape mismatch is an error before the program runs, never while it runs.
- 4-bit weights are an eighth of full precision: a 70B model fits where it otherwise would not.
- The full-precision path is kept, as the reference for checking the quantized one.
