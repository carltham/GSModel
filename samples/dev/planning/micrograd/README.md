# micrograd

How it is built. What it does: [architecture](../../architecture/micrograd/README.md).

Source: [../../originals/micrograd/](https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c), by Andrej Karpathy. MIT.

Automatic differentiation (autograd) in about 100 lines of Python, on single numbers, plus a small neural-network library on top. It shows what PyTorch's `loss.backward()` does, without tensors.

## Files

| File | What |
|---|---|
| [micrograd/engine.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/engine.py) | `Value`: one number, its gradient, and how it was made. 94 lines. |
| [micrograd/nn.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/nn.py) | `Neuron`, `Layer`, `MLP`, built from `Value`. 60 lines. |
| [test/test_engine.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/test/test_engine.py) | Compares the gradients with PyTorch's. |
| [demo.ipynb](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/demo.ipynb) | Trains a small classifier. |

## Data structures

**`Value`** ([engine.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/engine.py#L2)) holds:

- `data`: the number.
- `grad`: the derivative of the final result with respect to this number. Starts at 0.
- `_prev`: the values it was computed from: its children in the graph.
- `_backward`: a small function that passes `grad` on to the children, by the chain rule.

Every operation (`+`, `*`, `**`, `relu`) returns a new `Value` that remembers its inputs. Running a calculation therefore builds a graph of every step.

## Heavy lifting

[backward](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/engine.py#L54-L70):

1. **Topological sort:** a depth-first walk that lists every value after everything it depends on.
2. Set the output's `grad` to 1.
3. Walk the list in reverse and call each `_backward`.

Each `_backward` is one rule from calculus. For multiplication, `out = a * b` gives `a.grad += b.data * out.grad` and `b.grad += a.data * out.grad`.

The gradients are **added** (`+=`), because a value used twice gets gradient from both uses.

## Neural network

[nn.py](https://github.com/karpathy/micrograd/blob/7bc720e951fe422b8f8814aa5aa1b64121d26b4c/micrograd/nn.py): a `Neuron` is a weighted sum plus a bias, then ReLU; a `Layer` is a list of neurons; an `MLP` is a list of layers. `parameters()` collects every weight, so a training loop can do `loss.backward()` and then `p.data -= lr * p.grad`.

## Speed

None on purpose: one object per number. Fine for learning, unusable for an LLM. Tensor libraries (PyTorch, ggml, llm.c) apply the same idea to whole arrays at once.

## For REeX+

A direct port fits REeX+'s object model well:

- `Value` becomes a class created by factories (`Value.of(3.0)`, `Value.add(a, b)`), with a reference to its children.
- `_backward` closures become **polymorphism**: an abstract `Value` with subclasses `Add`, `Mul`, `Pow`, `Relu`, each with its own `backward()` method.
- The topological sort needs a **list** of objects and a **visited set** (or a visited flag on each `Value`).

Not needed for GSModel inference. It is the model for autograd if REeX+ ever trains without hand-written backward passes like llm.c's.
