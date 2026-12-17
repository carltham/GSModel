# llm.c

What it does. How it is built: [planning](../../planning/llm.c/README.md).

Trains a GPT-2 model from given starting weights on a text corpus, and writes sample text along the way. Every step of the model has a matching backward step, written out by hand, and the optimizer is written out too.

## Things

- **Configuration:** maximum sequence length, vocabulary size, number of layers, number of heads, width.
- **Parameters:** token and position embeddings; per layer, two norms with scale and shift, a combined query/key/value matrix with bias, an attention output matrix with bias, two feed-forward matrices with biases; a final norm.
- **Gradients:** one number per parameter: how the loss changes when that parameter changes.
- **Optimizer moments:** two more numbers per parameter: a running average of the gradient, and of its square.
- **Activations:** every intermediate result of the forward pass, kept for the backward pass.
- **Activation gradients:** one number per activation.
- **Batch:** several sequences of tokens at once, with the correct next token for each position: the targets.
- **Data:** the corpus, already turned into tokens; a training part and a validation part.

## Steps

1. Load the starting weights.
2. For each training step:
   1. Take the next batch.
   2. **Forward:** embeddings (token plus position); for each layer, norm, attention, add, norm, feed-forward with GELU, add; final norm; scores; softmax; loss: how unlikely the correct next tokens were.
   3. Set all gradients to zero.
   4. **Backward:** every forward step in exact reverse order, each turning the gradient of its output into gradients of its inputs and its parameters.
   5. **Update (AdamW):** for every parameter, update both moments, correct them for the early steps, and move the parameter against the gradient, scaled by the moments; shrink it slightly (weight decay).
3. Every few steps, measure the loss on validation data, and generate a sample.

## Rules

- A whole batch of positions is processed at once, so the main operation is a matrix times a matrix.
- The backward of a matrix product gives two gradients, one for the input and one for the weights, so a backward step costs about twice its forward.
- Gradients are added, never overwritten, within a step, because a value used in several places gets gradient from each use.
- Memory: parameters, gradients and both moments are four copies of the model's size, plus the activations.
- Each step is checked against a reference implementation for the same inputs.
