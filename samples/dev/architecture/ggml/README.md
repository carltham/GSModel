# ggml

What it does. How it is built: [planning](../../planning/ggml/README.md).

A tensor library: a program describes its calculation as a graph of operations on tensors, and the library then runs the graph, on whatever hardware is available. It is what runs the models of llama.cpp and whisper.cpp.

## Things

- **Tensor:** an array of numbers with up to four dimensions; its element format; the operation that produces it and that operation's inputs; optionally, a view into another tensor's numbers.
- **Element format:** full precision, half precision, or one of many quantized formats.
- **Quantized block:** a fixed number of weights (for example 32) stored in few bits each, plus a scale for the block, and in some formats nested scales.
- **Context:** one pool from which tensors are created, and freed together.
- **Graph:** the tensors of a calculation, in the order they must be computed.
- **Backend:** something that can run a graph: a processor, or a graphics processor.
- **Model file:** named settings, and named tensors with shape, format and position.

## Steps

1. Create a context; create the weight tensors; fill them from a model file.
2. Describe the calculation: each call (matrix product, add, norm, rotation, softmax, …) makes a new tensor that records its operation and inputs, and **computes nothing yet**.
3. Build the graph: from the result, collect every tensor it depends on, in order.
4. Plan memory: tensors that are never needed at the same time share space.
5. Run the graph on a backend, operation by operation, each split across the backend's workers.
6. For training: add the gradient tensors to the graph, and run an optimizer.

## Rules

- Describing and running are separate, so one description runs on any backend.
- A matrix product with quantized weights first converts its input to a matching quantized format, then multiplies in integers.
- Each operation has a simple reference version; fast versions must give the same result.
- Freeing a context frees all its tensors at once.
