# llama2.c

What it does. How it is built: [planning](../../planning/llama2.c/README.md).

Runs a Llama 2 model: takes a prompt, and writes text that continues it, or answers in a chat. Training happens elsewhere; this sample only runs a trained model. It is the smallest complete language model in the samples.

## Things

- **Configuration:** seven numbers: width, feed-forward width, number of layers, number of query heads, number of key/value heads, vocabulary size, maximum sequence length.
- **Weights:** token embeddings; per layer, two norm vectors, the query, key, value and output matrices, and three feed-forward matrices; a final norm vector; the output matrix, which may be the embedding table itself.
- **Run state:** the working vectors for one position, and the KV cache for every layer and every earlier position.
- **Tokenizer:** a vocabulary with a score for each merge.
- **Sampler:** temperature, top-p, and a seeded random generator.

## Steps

1. Load the configuration and the weights; create the run state.
2. Turn the prompt into tokens by byte-pair encoding: start from single characters and repeatedly merge the best-scoring pair.
3. For each position, one forward pass:
   1. Look up the token's embedding.
   2. For each layer: norm; compute query, key and value; rotate query and key by position (RoPE); store key and value in the cache; for each head, score the query against every cached key, turn the scores into weights (softmax), and mix the cached values by those weights; project back; add to the input. Then norm; feed-forward with a gated activation (SwiGLU); add to the input.
   3. Final norm; one score per vocabulary token.
4. Choose the next token: the best one, or a random one weighted by probability, optionally only among the most likely (top-p).
5. Turn the token back into text, and repeat.

## Rules

- The model is processed one position at a time.
- Several query heads may share one key/value head (grouped-query attention), which shrinks the cache.
- Position enters only through the rotation of query and key, not through an added vector.
- With the same seed, the same prompt gives the same text.
- A variant stores the weights as 8-bit integers in groups, each group with one scale: a quarter of the memory, with a small loss in quality.
