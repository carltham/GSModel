# minbpe

How it is built. What it does: [architecture](../../architecture/minbpe/README.md).

Source: [../../originals/minbpe/](https://github.com/karpathy/minbpe/tree/1acefe89412b20245db5a22d2a02001e547dc602), by Andrej Karpathy. MIT.

Byte Pair Encoding (BPE), the tokenizer of GPT-2, GPT-4 and Llama 3, in plain Python. It trains a vocabulary from text, encodes text to token ids, and decodes ids back to text.

## Files

| File | What |
|---|---|
| [minbpe/base.py](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/base.py) | Shared helpers (`get_stats`, `merge`) and the `Tokenizer` base class, with save and load. |
| [minbpe/basic.py](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/basic.py) | `BasicTokenizer`: BPE on raw bytes. 74 lines. Start here. |
| [minbpe/regex.py](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/regex.py) | `RegexTokenizer`: splits the text with a regular expression first, as GPT-2 and GPT-4 do; special tokens. |
| [minbpe/gpt4.py](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/gpt4.py) | `GPT4Tokenizer`: reproduces GPT-4's tokenizer from the `tiktoken` package's data. |
| [train.py](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/train.py) | Trains on [tests/taylorswift.txt](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/tests/taylorswift.txt). |
| [exercise.md](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/exercise.md), [lecture.md](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/lecture.md) | Exercise and lecture notes. |

## Data structures

- **ids:** a list of ints. At the start, the UTF-8 bytes of the text, 0 to 255.
- **merges:** a map from a pair of ids to a new id, for example `(101, 32) → 256`.
- **vocab:** a map from id to bytes. 0 to 255 are single bytes; each merge adds the concatenation of its pair.

## Heavy lifting

**Training** ([basic.py train](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/basic.py#L20)): repeat `vocab_size − 256` times:

1. [get_stats](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/base.py#L13): count every pair of neighbouring ids.
2. Take the most frequent pair.
3. [merge](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/base.py#L25): replace every occurrence of that pair with a new id.
4. Record the merge.

**Encoding** ([basic.py encode](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/basic.py#L57)): start from bytes, and repeatedly apply the merge with the lowest id that occurs, the earliest learned, until none applies.

**Decoding:** look up each id's bytes, join them, and decode as UTF-8.

**Regex split** ([regex.py](https://github.com/karpathy/minbpe/blob/1acefe89412b20245db5a22d2a02001e547dc602/minbpe/regex.py#L18-L19)): GPT-2 and GPT-4 first cut the text into words, numbers, punctuation and spaces, and never merge across these pieces. The patterns use Unicode classes such as `\p{L}`, which need the `regex` package rather than Python's `re`.

Counting and merging are simple loops. The cost is in repeating them: training is O(merges × text length), which is slow in Python on large text, and fine for small vocabularies.

## For REeX+

GSModel needs **encode and decode** only; training a vocabulary can stay in Python at first. It needs:

- A byte array, or strings with byte access, to get UTF-8 bytes.
- An int list that can grow and shrink, for `ids`.
- A map from an int pair to an int (the merges), and from an int to bytes (the vocab).
- Reading the vocabulary from a file.

A Unicode regex for GPT-2 and GPT-4-style splitting is a large feature. To avoid it: use a Llama 2-style tokenizer, as in [llama2.c](../llama2.c/README.md), which needs no regex; or a byte-level tokenizer, with vocabulary size 256, for a first toy model.
