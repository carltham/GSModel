# yalm

What it does. How it is built: [planning](../../planning/yalm/README.md).

"Yet Another Language Model". Runs Mistral, Mixtral and Llama-style models, fast, as a lesson in making inference fast: each speed step is explained, and every fast operation is checked against a simple one.

## Things

- **Configuration:** sizes, norm kind, activation kind, rotation settings, experts.
- **Block:** one layer: its weights, and its forward step.
- **Model:** the embedding table, the list of blocks, the final norm, the output matrix.
- **Inference state:** working vectors and the KV cache.
- **Modes:**
  - **Completion:** continue a prompt.
  - **Perplexity:** measure how well the model predicts a text.
  - **Passkey:** test whether the model can find a hidden number in a long text.

## Steps

1. Read the model file; build the model as a list of blocks.
2. For each position: copy the embedding; run each block (norm, attention, norm, feed-forward, optionally with experts); final norm; scores.
3. Choose the next token, or record the score of the known next token in perplexity mode.

## Rules

- Each block owns its weights and its forward step.
- Every operation exists in a simple form and a fast form, and a test compares them.
- A sliding window can limit how far back attention looks, to bound the cost of long texts.
- The speed path, from slow to fast: one worker, then many; then smaller weights; then a graphics processor; then fewer, larger operations.
