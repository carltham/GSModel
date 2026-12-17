# How to Run This Project

This repository contains code for implementing a GPT-like LLM from scratch. This guide covers how to run the various components of the project.

## Prerequisites

- Python 3.10 or higher (< 3.15)
- PyTorch (automatically installed via dependencies)
- For GPU support: CUDA-compatible GPU and appropriate CUDA/cuDNN versions

## Setup

### 1. Install Dependencies

Using pip:
```bash
pip install -r requirements.txt
```

Or using uv (recommended):
```bash
uv sync
```

Or using pixi:
```bash
pixi install
```

### 2. Set Python Path

The `llms_from_scratch` package is located in the `pkg/` directory. Set PYTHONPATH to enable imports:

```bash
export PYTHONPATH=/path/to/LLMs-from-scratch/pkg:$PYTHONPATH
```

Replace `/path/to/LLMs-from-scratch` with the actual repository path.

### 3. Optional: Install Bonus Dependencies

For advanced model architectures (Qwen3, Gemma, Llama3, etc.), install bonus dependencies:

```bash
pip install safetensors tokenizers huggingface_hub transformers
```

These enable additional model variants and pretrained weight compatibility.

## Running the Code

### Training a GPT Model

To train a GPT model from scratch:

```bash
python ch05/01_main-chapter-code/gpt_train.py
```

This script trains a small GPT model on a sample dataset. You can modify the script to adjust hyperparameters, dataset, and model size.

### Generating Text

To generate text using a trained model:

```bash
python ch05/01_main-chapter-code/gpt_generate.py
```

This requires a trained model checkpoint. By default, it generates text based on a prompt.

### Downloading Pretrained Weights

To download pretrained model weights from HuggingFace:

```bash
python ch05/01_main-chapter-code/gpt_download.py
```

### Running Tests

First, ensure PYTHONPATH is set (see Setup section above).

Run the full test suite:

```bash
export PYTHONPATH=/path/to/LLMs-from-scratch/pkg:$PYTHONPATH
python3 -m pytest -v
```

Run only core tests (skips optional/advanced model tests):

```bash
python3 -m pytest pkg/llms_from_scratch/tests/ -v
```

Run chapter-specific tests:

```bash
python3 -m pytest pkg/llms_from_scratch/tests/test_ch05.py -v
```

Run chapter test scripts directly:

```bash
python3 ch05/01_main-chapter-code/tests.py
```

### Jupyter Notebooks

To explore the code interactively, use Jupyter:

```bash
jupyter lab
```

Then navigate to and open any `.ipynb` file. Key notebooks include:

- `ch02/01_main-chapter-code/ch02.ipynb` — Working with Text Data
- `ch03/01_main-chapter-code/ch03.ipynb` — Attention Mechanisms
- `ch04/01_main-chapter-code/ch04.ipynb` — Implementing GPT from Scratch
- `ch05/01_main-chapter-code/ch05.ipynb` — Pretraining on Unlabeled Data
- `ch06/01_main-chapter-code/ch06.ipynb` — Finetuning for Text Classification
- `ch07/01_main-chapter-code/ch07.ipynb` — Finetuning to Follow Instructions

## Common Tasks

### Finetune a Model for Text Classification

```bash
python ch06/01_main-chapter-code/gpt_class_finetune.py
```

### Finetune with LoRA (Parameter-Efficient)

See `appendix-E/01_main-chapter-code/appendix-E.ipynb` for LoRA finetuning examples.

### Run with Different Configurations

Most scripts accept command-line arguments to customize:
- Model size
- Learning rate
- Number of epochs
- Batch size
- Dataset

Check the script's argument parser for available options:

```bash
python ch05/01_main-chapter-code/gpt_train.py --help
```

## Troubleshooting

### Import Errors (`ModuleNotFoundError: No module named 'llms_from_scratch'`)

**Cause:** PYTHONPATH not set to include the `pkg/` directory.

**Solution:**
```bash
export PYTHONPATH=/full/path/to/LLMs-from-scratch/pkg:$PYTHONPATH
```

Verify it worked:
```bash
python3 -c "from llms_from_scratch.ch04 import GPTModel; print('Success')"
```

### Missing Module Errors (`safetensors`, `tokenizers`, `huggingface_hub`)

**Cause:** Optional bonus dependencies not installed.

**Solution:**
```bash
pip install safetensors tokenizers huggingface_hub transformers
```

These are needed for advanced model variants (Qwen3, Gemma, Llama3, etc.) but not required for core GPT functionality.

### CUDA/GPU Errors (`CUDA error: no kernel image is available`)

**Cause:** PyTorch was built for a different GPU architecture than your hardware supports.

**Solution:**
1. Check GPU compute capability: `nvidia-smi` (look for Compute Capability)
2. Reinstall PyTorch for your GPU:
   ```bash
   # For CPU-only (recommended if GPU issues persist)
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```
   
   Or reinstall with your specific CUDA version (e.g., for CUDA 12.6):
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   ```

### Python Version Issues

**Check your Python version:**
```bash
python3 --version
```

**Required:** Python 3.10 or higher (< 3.15)

### General Debugging

1. Check [troubleshooting.md](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/troubleshooting.md) in the repository root
2. Ensure all dependencies are installed: `pip install -r requirements.txt`
3. Verify pytest can find tests: `python3 -m pytest --collect-only`
4. Run pytest in verbose mode: `python3 -m pytest -vv --tb=short`
5. Check the [setup directory](https://github.com/rasbt/LLMs-from-scratch/tree/c41a0229e67b367d2489b1316a1d63e675171d58/setup) for additional environment configuration

## Project Structure

- `ch01-ch07/` — Chapter-specific code and exercises
- `appendix-A` through `appendix-E/` — Appendix materials and solutions
- `pkg/` — Main package code
- `setup/` — Environment setup instructions
- `conftest.py` — Pytest configuration

## Test Results

When all dependencies are properly installed and PYTHONPATH is set, you should see:

- ✅ **42 tests passing** — Core LLM functionality (chapters 2-7)
- ⏭️ **32 tests skipped** — Optional tests requiring specific hardware or advanced features
- ❌ **9 failures** — GPU compatibility and environment issues (not code defects)
- ⚠️ **17 errors** — Missing optional dependencies

**See [TEST-RESULTS.md](./TEST-RESULTS.md) for detailed breakdown and explanations.**

### Expected Outcomes

**With core dependencies only:**
- All 42 core chapter tests pass ✅
- Advanced model tests skip or error (expected)

**With bonus dependencies installed:**
```bash
pip install safetensors tokenizers huggingface_hub transformers
```
- Additional Llama3, Qwen3, Gemma model tests become available
- More comprehensive model architecture validation
- Fewer errors in test suite

**GPU-related test failures are expected if:**
- Your GPU architecture doesn't match the PyTorch build
- CUDA is not properly configured
- Training tests run on incompatible hardware

**Resolution:** See [TEST-RESULTS.md](./TEST-RESULTS.md) for specific failure reasons and solutions. These indicate environmental setup issues, not code defects.

## Additional Resources

- [README.md](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/README.md) — Full project overview
- [Book on Amazon](https://www.amazon.com/gp/product/1633437167) — Official book
- [GitHub Repository](https://github.com/rasbt/LLMs-from-scratch) — Original source
- [troubleshooting.md](https://github.com/rasbt/LLMs-from-scratch/blob/c41a0229e67b367d2489b1316a1d63e675171d58/troubleshooting.md) — Additional troubleshooting guide
