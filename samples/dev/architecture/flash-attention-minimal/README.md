# flash-attention-minimal

What it does. How it is built: [planning](../../planning/flash-attention-minimal/README.md).

Computes attention (queries against keys, softmax, weighted values) with the same result as the usual way, but **without ever storing the full table of scores**. Forward only.

## The problem

For N positions, the usual way builds an N × N table of scores, applies softmax to each row, then multiplies by the values. For long texts the table is huge, and the time goes to storing and re-reading it.

## Things

- **Query, key, value:** one vector per position and head.
- **Tile:** a fixed number of consecutive rows of the queries, or of the keys and values.
- **Running maximum** (per query row): the largest score seen so far.
- **Running sum** (per query row): the sum of the exponentiated scores so far.
- **Output:** one vector per position and head, updated tile by tile.

## Steps

For each tile of keys and values:

1. Bring the tile into fast local memory.
2. For each tile of queries:
   1. Score the queries against the tile's keys, scaled; note each row's maximum.
   2. Exponentiate each score minus the row maximum; sum per row.
   3. Combine with the running maximum and sum: if the maximum grew, scale down what was summed and output before.
   4. Add this tile's weighted values to the output, and store the new maximum and sum.

## Rules

- **Online softmax:** softmax can be computed piece by piece, if the running maximum and sum are kept and earlier results are rescaled when the maximum changes.
- The score table never exists in full; memory grows with N, not N × N.
- The result equals the usual attention, up to rounding.
