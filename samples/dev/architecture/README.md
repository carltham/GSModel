# Architecture

What each sample does, free of technology: no languages, libraries, file formats or hardware. How each is built is in [planning](../planning/README.md).

## The samples

| Sample | Does |
|---|---|
| [llama2.c](llama2.c/README.md) | Runs a Llama model: text in, text out. |
| [llm.c](llm.c/README.md) | Trains a GPT-2 model. |
| [micrograd](micrograd/README.md) | Computes gradients automatically. |
| [minbpe](minbpe/README.md) | Turns text into tokens and back. |
| [ggml](ggml/README.md) | Describes a calculation as a graph of tensor operations, then runs it. |
| [llama3.java](llama3.java/README.md) | Runs a Llama 3 model, with one tensor kind per weight format. |
| [calm](calm/README.md) | Runs many model families, fast, with weights stored in few bits. |
| [yalm](yalm/README.md) | Runs a model, fast, with every speed step explained. |
| [flash-attention-minimal](flash-attention-minimal/README.md) | Computes attention without storing the full score table. |
| [llama2.rs](llama2.rs/README.md) | Runs a Llama model, with 4-bit weights and sizes fixed in advance. |
| [LLMs-from-scratch](LLMs-from-scratch/README.md) | Builds, trains and fine-tunes a GPT-2 model, step by step. |

## Things every model has

- **Token:** a number standing for a piece of text.
- **Vocabulary:** every token and the text it stands for.
- **Embedding:** a vector of numbers for each token.
- **Weights:** the learned numbers: matrices and vectors.
- **Layer:** one step of the model, repeated many times with different weights. Each layer has an attention part and a feed-forward part.
- **Attention:** each position looks back at earlier positions and mixes in what is relevant.
- **Feed-forward:** each position is transformed on its own.
- **Norm:** rescales a vector so its size stays stable.
- **KV cache:** the keys and values of earlier positions, kept so they are not recomputed.
- **Logits:** one score per vocabulary token, for the next token.

## Steps every inference sample takes

1. Load the configuration and the weights.
2. Turn the prompt into tokens.
3. For each position: look up the embedding; for each layer, norm, attention, norm, feed-forward; then a final norm and one score per vocabulary token.
4. Choose the next token from the scores.
5. Repeat from step 3 with that token, until done.

## Steps training adds

1. Run the model on known text, and measure how wrong its next-token scores are: the loss.
2. Run every step backwards to find how each weight changed the loss: the gradients.
3. Move each weight a little against its gradient: the optimizer.

## Rules

- Almost all the work is one operation: a matrix times a vector, one dot product per output row. Everything else is a short pass over one vector.
- Generating text is limited by how fast the weights can be read, not by arithmetic. Fewer bytes per weight means faster text.
- Each position only looks at itself and earlier positions, never later ones.
- Training costs about three times as much as inference per position: one forward, and a backward that costs about twice as much.
