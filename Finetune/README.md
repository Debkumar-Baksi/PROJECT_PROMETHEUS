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

- Python 3.8+
- torch
- transformers
- datasets

Install dependencies with pip:

```bash
pip install torch transformers datasets
```

For GPU acceleration (optional but recommended):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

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
You: What is machine learning?
AI: Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed...

You: exit
```

**Output files**

- `./my_model/` — Directory containing the fine-tuned model and tokenizer
  - `pytorch_model.bin` — Fine-tuned model weights
  - `config.json` — Model configuration
  - `tokenizer.json` — Tokenizer vocabulary and merging rules
  - `training_args.bin` — Training configuration
  - `trainer_state.json` — Training state information

**Notes**

- **GPU vs CPU**: The script automatically uses CUDA if available. Training on CPU will be significantly slower. For the default GPT-2 model, training takes a few minutes on GPU.
- **Model Customization**: Change the `MODEL` variable to fine-tune different pre-trained models (e.g., Llama 2, Mistral, Falcon).
- **Dataset Customization**: The script uses the "starhopp3r/TinyChat" dataset by default. Replace it with any Hugging Face text dataset (e.g., `"wikitext"`, `"openwebtext"`, `"cerebras/SlimPajama-627B"`).
- **Batch Size & Epochs**: Adjust `per_device_train_batch_size` and `num_train_epochs` in the `TrainingArguments` based on your GPU memory and desired training duration.
- **Max Length**: The tokenizer truncates sequences to 1024 tokens. Adjust `max_length=1024` in the `tokenize()` function for longer or shorter sequences.
- **Generation Parameters**:
  - `max_new_tokens=100` — Maximum length of generated text
  - `temperature=0.7` — Controls randomness (higher = more diverse, lower = more deterministic)
  - `top_p=0.9` — Nucleus sampling parameter (0.9 = keep top 90% probability mass)
- **Prompt Format**: The script uses the `[INST]` format. Modify the `prompt` variable to use different prompt formats if fine-tuning on instruction-following datasets.
- **FP16 Training**: Half-precision training is automatically enabled on GPU to reduce memory usage and speed up training.
- **Data Removal**: The script removes original columns after tokenization to save memory. Original text is not retained.

If you want to change the model, dataset, or hyperparameters permanently, modify the corresponding variables in `finetune.py`.
