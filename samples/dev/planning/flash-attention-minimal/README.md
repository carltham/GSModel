# flash-attention-minimal

How it is built. What it does: [architecture](../../architecture/flash-attention-minimal/README.md).

Source: [../../originals/flash-attention-minimal/](https://github.com/tspeterkim/flash-attention-minimal/tree/00f8f46712d493665c900c32fa3a261c8ef3e20c), by Peter Kim (tspeterkim). Apache-2.0.

The Flash Attention algorithm in one CUDA kernel of about 100 lines, forward pass only. It computes the same result as normal attention, but without ever storing the full table of attention scores.

## Files

| File | What |
|---|---|
| [flash.cu](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu) | The kernel, and a PyTorch C++ wrapper that allocates and launches it. |
| [main.cpp](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/main.cpp) | Registers the wrapper as a PyTorch extension. |
| [bench.py](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/bench.py) | Compares the kernel with plain attention in PyTorch, for correctness and speed. |

PyTorch here only allocates the tensors and launches the kernel; the maths is entirely in [forward_kernel](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu#L5).

## Heavy lifting

[forward_kernel](https://github.com/tspeterkim/flash-attention-minimal/blob/00f8f46712d493665c900c32fa3a261c8ef3e20c/flash.cu#L5): one thread block per (batch, head); one thread per query row in a tile.

- The tiles of the [architecture](../../architecture/flash-attention-minimal/README.md) are `Bc` rows of K and V and `Br` rows of Q, 32 each.
- Each K/V tile goes into **shared memory**, the GPU's fast on-chip memory: `Qi`, `Kj`, `Vj` and `S` share one `extern __shared__` array.
- The running maximum and sum are the arrays `m` and `l` in GPU main memory, one entry per query row; `O` is the output.
- `__syncthreads()` after loading a tile, and again before the next one, so no thread reads a tile that is being replaced.
- `__expf` is the GPU's fast exponential.

## Limits

- Forward only; no backward pass for training.
- Fixed tile sizes (32 × 32), float32 only, no causal mask.
- Simple on purpose: the real Flash Attention is far faster.

## For REeX+

- The **online softmax** idea applies on the CPU too: attention over a long KV cache, in chunks, without one big score array. That helps on a small device with little memory.
- Running this kernel itself needs a GPU binding (a CUDA driver in REeX terms), so it is for later.
