# micrograd

What it does. How it is built: [planning](../../planning/micrograd/README.md).

Computes gradients automatically, one number at a time, and trains small neural networks with them. It shows what automatic differentiation is, without tensors.

## Things

- **Value:** one number, its gradient, the values it was computed from, and the rule for passing its gradient back to them.
- **Graph:** every value of a calculation, linked to its inputs. It is built by running the calculation.
- **Neuron:** a weighted sum of its inputs plus a bias, then an activation (ReLU).
- **Layer:** a list of neurons.
- **Network (MLP):** a list of layers.
- **Parameters:** every weight and bias in a network.

## Steps

1. Compute: each operation (add, multiply, power, ReLU) makes a new value that remembers its inputs and its rule.
2. **Backward**, from the final value:
   1. Order every value so that each comes after everything it depends on (a topological sort).
   2. Set the final value's gradient to 1.
   3. Walk the order in reverse; each value applies its rule, adding to its inputs' gradients.
3. Train: compute the loss, reset all gradients, run backward, move each parameter against its gradient; repeat.

## Rules

- Each operation knows only its own derivative; the chain rule joins them.
- Gradients are added, because a value used twice gets gradient from both uses.
- One object per number: correct, and far too slow for a language model. Tensor libraries do the same per array.
