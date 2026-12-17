# Planning

How GSModel is built. What it does is in [../architecture/README.md](../architecture/README.md).
Each section is marked **decided** or **open**.

## Languages — decided

GSModel is written in the REeX family. Each part goes in the lowest language that can hold it.

| Language | Holds in GSModel |
|---|---|
| **REeXM** | Model, layer, attention, feed-forward, norm, cache, scores, sampler, tokenizer, model file reading, training. Starts as a library in REeX+. |
| **REeX+** | Float arrays, the operations, compute (reference and GPU), parallel loops, random numbers. |
| **REeX** | Memory manager, files, running tools on the host, the API. |

None of the three has a user interface; GSModel is used through its API only.

REeX+ does not exist yet. What it must offer is listed in
[../../samples/dev/planning/README.md](../../samples/dev/planning/README.md#what-reex-needs-by-sample).

## Template — decided

- The logic of llama2.c (`run.c`), in the object design of llama3.java.
  See [llama2.c](../../samples/dev/planning/llama2.c/README.md) and
  [llama3.java](../../samples/dev/planning/llama3.java/README.md).
- First model: `stories15M.bin` (TinyStories, llama2.c format) with llama2.c's `tokenizer.bin`.
- **Open:** the model family after that. Llama style is recommended: llama2.c and llama3.java
  already run it.

## Things to code

| Thing | Language | Built as | From |
|---|---|---|---|
| Token, vocabulary, tokenizer | REeXM | Byte-pair merges by score; encode and decode | llama2.c `encode`; minbpe for training a tokenizer |
| Configuration, model file | REeXM | llama2.c format first; GGUF later | llama2.c; llama3.java |
| Weight format | REeXM | 32-bit floats first; 8-bit groups with a shared scale next | llama2.c `runq.c`; llama3.java |
| Operations | REeX+ | Matrix times vector, RMS norm, softmax, rotary positions, SiLU, addition | llama2.c `forward` |
| Compute | REeX+ | A CPU compute as the reference; a GPU compute as a driver | llama3.java; calm; yalm |
| Cache | REeXM | Keys and values per layer, per position | llama2.c |
| Sampler | REeXM | Argmax at temperature 0; temperature; top-p; xorshift random numbers from the seed | llama2.c `sample_argmax`, `sample_mult`, `sample_topp` |
| Session | REeXM | Tokens so far and cache, kept between prompts | llama3.java |
| Memory manager | REeX | REeX's factory memory manager; GPU memory goes through it too | GS-REeX |
| API | REeX | **Open:** how clients reach it, for example standard input and output, or a socket | – |
| Tools | REeX | See below | – |

## GPU compute — open

The machine: RTX 3060, 12 GB, compute capability 8.6. The CUDA driver library is installed; the
CUDA toolkit (`nvcc`) is not. Vulkan is installed. gcc 13.3.

| Way | Needs | Note |
|---|---|---|
| gcc OpenMP offload | `gcc-13-offload-nvptx` (not installed) | Recommended first: REeX+ already emits C for gcc |
| PTX through the CUDA driver library | Nothing more | REeX+ writes PTX itself |
| CUDA C | CUDA toolkit | Most examples; not installed |
| Vulkan compute (SPIR-V) | Nothing more | Not tied to NVIDIA |

The CPU compute is built first and stays the reference: every GPU result is checked against it.

## Tools — open

- **Call form.** Two marker tokens around the call, with the tool's name and inputs between them.
  The session holds back text from the first marker, so the client never sees a call.
- **Call tokens.** While writing a call, the sampler chooses the most likely token, so calls come
  out exact.
- **Running.** The tool program is started directly with its inputs as arguments, never through a
  shell.
- **Allowed list and limit.** Read from a settings file per session. **Open:** the default limit
  on tool calls per answer.
- **First tool: `ocr(page)`.** Tesseract, PaddleOCR and Surya 0.17 vote; GLM-OCR decides split
  words. Taken from GS-ModelBench's OCR evaluation.
- **Model.** `stories15M` cannot write tool calls. Tools need a model trained for them.

## Training — open

llm.c is the template. **Open:** what GSModel trains: a small model from scratch, or further
training of an existing one.

## Testing

- `stories15M.bin` with the same prompt and seed gives the same tokens as llama2.c's `run.c`.
- Every compute matches the CPU compute within rounding.
