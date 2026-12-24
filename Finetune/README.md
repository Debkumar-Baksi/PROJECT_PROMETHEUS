# Fine-tuning LLM Script

This repository contains a fine-tuning script (`finetune.py`) that loads a pre-trained language model from Hugging Face, fine-tunes it on a custom text dataset, and provides an interactive inference interface.

**What it does**

- Loads a pre-trained language model (GPT-2 by default) and its tokenizer from Hugging Face.
- Automatically detects GPU availability and uses CUDA if available, otherwise falls back to CPU.
- Loads a text dataset from Hugging Face (TinyChat by default).
- Tokenizes the entire dataset with a maximum length of 1024 tokens.
- Sets up a data collator for language modeling without masked language modeling (MLM).
- Fine-tunes the model using the Hugging Face `Trainer` API with configurable hyperparameters.
- Saves the fine-tuned model and tokenizer to disk.
- Loads the saved model and runs an interactive inference loop where users can ask questions and receive AI-generated responses.
- Supports sampling-based text generation with configurable temperature and top-p parameters.

**Requirements**

- Python 3 (a version supported by current PyTorch and Transformers)
- torch
- transformers
- datasets
- accelerate (needed by `Trainer`)

Install dependencies with pip:

```bash
pip install torch transformers datasets accelerate
```

For GPU training, install the PyTorch build that matches your CUDA version. The [PyTorch install page](https://pytorch.org/get-started/locally/) gives the right command.

**Usage**

1. Open a terminal in the Finetune folder.
2. (Optional) Modify the MODEL and dataset variables in `finetune.py`:
   - `MODEL`: Change to any Hugging Face model ID (e.g., `"openai-community/gpt2"`, `"meta-llama/Llama-2-7b"`)
   - `ds = load_dataset(...)`: Change to your desired text dataset from Hugging Face

3. Run the script:

```bash
python finetune.py
```

4. The script will:
   - Fine-tune the model on the dataset (1 epoch by default)
   - Save the model and tokenizer to `./my_model/`
   - Enter an interactive inference loop

5. In the interactive loop:
   - Type your question/prompt at the `You: ` prompt
   - The model will generate a response
   - Type `exit` to quit

**Example**

```
You: What do you like to do?
AI: <the model's reply>

You: exit
```

GPT-2 is a small model, so expect short, simple replies that are often wrong.

**Output files**

- `./my_model/` — Directory containing the fine-tuned model and tokenizer
  - `model.safetensors` — Fine-tuned model weights
  - `config.json` — Model configuration
  - `tokenizer.json` — Tokenizer vocabulary and merging rules
  - `checkpoint-<step>/` — Checkpoint saved at the end of the epoch, including the training state

**Notes**

- **GPU vs CPU**: The script automatically uses CUDA if available. Training on CPU will be significantly slower. Training time depends on your hardware and the size of the dataset.
- **Model Customization**: Change the `MODEL` variable to fine-tune different pre-trained models (e.g., Llama 2, Mistral, Falcon).
- **Dataset Customization**: The script uses the "starhopp3r/TinyChat" dataset by default. A replacement needs a `train` split and a `text` column. Some datasets also need a configuration name, for example `load_dataset("wikitext", "wikitext-2-raw-v1")`.
- **Batch Size & Epochs**: Adjust `per_device_train_batch_size` and `num_train_epochs` in the `TrainingArguments` based on your GPU memory and desired training duration.
- **Max Length**: The tokenizer truncates sequences to 1024 tokens. Adjust `max_length=1024` in the `tokenize()` function for shorter sequences. 1024 is the most GPT-2 supports.
- **Generation Parameters**:
  - `max_new_tokens=100` — Maximum length of generated text
  - `temperature=0.7` — Controls randomness (higher = more diverse, lower = more deterministic)
  - `top_p=0.9` — Nucleus sampling parameter (0.9 = keep top 90% probability mass)
- **Prompt Format**: The script uses the `[INST]` format. Modify the `prompt` variable to use different prompt formats if fine-tuning on instruction-following datasets.
- **FP16 Training**: Half-precision training is automatically enabled on GPU to reduce memory usage and speed up training.
- **Data Removal**: The script removes original columns after tokenization to save memory. Original text is not retained.

If you want to change the model, dataset, or hyperparameters permanently, modify the corresponding variables in `finetune.py`.
