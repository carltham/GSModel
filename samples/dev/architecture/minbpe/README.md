# minbpe

What it does. How it is built: [planning](../../planning/minbpe/README.md).

Byte-pair encoding: the tokenizer of GPT-2, GPT-4 and Llama 3. It learns a vocabulary from text, turns text into tokens, and turns tokens back into text.

## Things

- **Ids:** a list of numbers. At the start, the text's bytes, 0 to 255.
- **Merge:** a pair of ids that becomes one new id.
- **Merges:** every merge learned, in order. The order is the priority.
- **Vocabulary:** for each id, the bytes it stands for. A merged id stands for the bytes of its pair, joined.
- **Split pattern:** an optional rule that cuts text into pieces (words, numbers, punctuation, spaces) before merging.
- **Special tokens:** ids for markers, such as end of text, that are never merged.

## Steps

**Train**, to a chosen vocabulary size:

1. Start from the text's bytes.
2. Count every pair of neighbouring ids.
3. Take the most frequent pair, give it the next new id, and replace every occurrence.
4. Record the merge; repeat until the vocabulary is full.

**Encode:**

1. Optionally cut the text into pieces by the split pattern.
2. Start from the bytes of each piece.
3. Repeatedly apply the earliest-learned merge that occurs, until none applies.

**Decode:** join the bytes of each id, and read them as text.

## Rules

- Every text can be encoded, because every byte is already a token.
- Merges never cross piece boundaries when a split pattern is used.
- Encoding applies merges in the order they were learned, not by frequency in the new text.
- Decoding may meet bytes that are not valid text on their own; they are replaced, not refused.
