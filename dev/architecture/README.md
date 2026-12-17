# Architecture

What GSModel does. How it is built belongs in planning.

## What it is

GSModel is a language model: given text, it writes text that continues it, or answers it in a conversation. It runs a trained model, and trains one.

## Things

- **Token:** a number standing for a piece of text.
- **End token:** the token that ends an answer.
- **Vocabulary:** every token, and the bytes it stands for.
- **Tokenizer:** turns text into tokens, and tokens back into text.
- **Configuration:** the model's sizes: vocabulary size, width, feed-forward width, number of layers, number of heads, longest text.
- **Weights:** the learned numbers: the token embeddings; each layer's weights; the final norm; the output weights.
- **Weight format:** how weights are stored: in full, or in fewer bits per weight, in groups with a shared scale.
- **Model file:** holds the configuration, the vocabulary, and the weights.
- **Model:** the configuration, the weights, and the layers.
- **Layer:** one stage of the model, repeated with different weights: norm, attention, norm, feed-forward.
- **Attention:** each position looks back at itself and earlier positions, and mixes in what is relevant.
- **Feed-forward:** each position is transformed on its own.
- **Norm:** rescales a vector so its size stays stable.
- **Cache:** the keys and values of earlier positions, kept so they are not computed again.
- **Scores:** one number per vocabulary token, for the next token.
- **Sampler:** chooses the next token from the scores, with a temperature and a seed.
- **Operations:** the maths the model is made of: matrix times vector, norm, softmax, position rotation, activation, addition; for training, also each of them backwards, the loss, and moving the weights.
- **Compute:** what carries out the operations. There may be several; one is the reference.
- **Session:** one conversation: its tokens so far, and its cache.
- **Memory manager:** holds all memory, on every compute.
- **API:** how clients use GSModel: start or continue a session, send a prompt, get tokens back as they are made.
- **Prompt:** text a client sends.
- **Tool:** a program installed on the host that a session may run: its name, a description, and the inputs it accepts. Each session has a list of allowed tools, and a limit on tool calls per answer.
- **Tool call:** text in a fixed form that names a tool and its inputs.
- **Training text:** known text, in batches; part of it is kept back to measure the loss on.

## Steps

### Start

1. Load the model file: configuration, vocabulary, and weights in their weight format.
2. Place the weights on the compute.

### Run

1. Start a session through the API, with its allowed tools, tool-call limit, temperature and seed; or continue one.
2. Turn the prompt, with the descriptions of the allowed tools, into tokens.
3. Run all prompt tokens through the model, filling the cache.
4. Choose the next token from the scores.
5. Turn it into text, and return it through the API, token by token, holding back text that belongs to a tool call.
6. If the tokens written so far end in a tool call: stop writing; check the call against the allowed tools; run the tool; cut its result to fit the room left before the longest text; run the call's last token and the result's tokens through the model; go on from step 4.
7. Otherwise, run that token through the model, and repeat from step 4, until an end token, the longest text, or the tool-call limit.

### One token through the model

1. Look up its embedding.
2. For each layer: norm; attention, with the cache; add to the input; norm; feed-forward; add to the input.
3. Final norm; scores.

### Train

1. Take a batch of known text.
2. Run it through the model; measure how wrong the next-token scores were: the loss.
3. Run every operation backwards, to find each weight's effect on the loss.
4. Move each weight a little against that effect.
5. Repeat; now and then, measure the loss on text not trained on, and save the weights.

## Rules

- GSModel has no user interface of its own; it is used only through its API.
- The model is the same everywhere; only the compute differs.
- The model never does maths itself; it asks the compute for operations.
- Every compute gives the same results as the reference compute, within rounding, and is checked against it.
- The weights are placed on the compute once, and stay there; in training, they come back only to be saved.
- While a token runs, everything stays on the compute; only the scores come back, or in training, the loss.
- The model never depends on the weight format; only the operations on weights do.
- A position never looks at later positions.
- On the same compute, the same model file, prompt, seed and tool results give the same text.
- The model never runs a tool; the session runs the tool calls in the text written.
- Only tools on the session's allowed list are run, and only with the inputs they accept.
- The client sees only the model's own text; tool calls and tool results are never returned.
- All memory, also the compute's, goes through the memory manager. When memory runs out, GSModel stops, logs the reason, and releases all its memory.
