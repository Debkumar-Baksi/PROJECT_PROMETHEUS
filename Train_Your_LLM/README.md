# Train Your LLM

A practical guide and implementation for training a custom GPT-like Large Language Model from scratch using PyTorch.

## What It Is

This repository contains a complete end-to-end pipeline for building and training a custom transformer-based language model. It implements:

- **Custom Tokenizer**: A ByteLevelBPE tokenizer trained on WikiText-2 dataset
- **Transformer Architecture**: From-scratch implementation of:
  - Multi-head attention
  - Positional embeddings
  - Transformer blocks with feed-forward networks
  - Layer normalization and residual connections
- **Training Loop**: Full training pipeline with loss tracking and checkpointing
- **Evaluation**: Perplexity calculation on validation data
- **Text Generation**: Sampling-based text generation with temperature and top-k filtering

## Why It Is

This project demonstrates:

1. **Learning Resource**: Understand how modern LLMs work by implementing core components from scratch
2. **Hands-On Practice**: See the complete workflow from data preparation to inference
3. **Customization**: Use as a foundation for experimenting with different architectures, hyperparameters, and datasets
4. **Production Patterns**: Learn best practices like checkpointing, progress tracking, and evaluation metrics

## How to Use It

### Prerequisites

- Python 3.8+
- GPU recommended (CUDA support for faster training)
- Weights & Biases account for experiment tracking. To run without one, set the environment variable `WANDB_MODE=offline` before you start Jupyter

### Setup

1. **Install dependencies**:
   ```bash
   uv pip install torch numpy transformers datasets tokenizers wandb tqdm matplotlib
   ```

2. **Run the notebook**:
   - Open `llm.ipynb` in Jupyter/VS Code
   - Execute cells sequentially from top to bottom

### Execution Steps

The notebook is divided into these sections:

**Setup** (first three cells): Install and import the dependencies

**Data**: Load the WikiText-2 dataset
- Downloads the training and validation splits
- Prints the training set size and a sample

**Building a Tokenizer**: Train the ByteLevelBPE tokenizer
- Creates a vocabulary of 30,000 tokens
- Saves the tokenizer to the `tokenizer/` directory

**Processing the Dataset**: Tokenize the entire dataset
- Pads and truncates sequences to `max_length=128` tokens
- Converts to PyTorch format

**Model Architecture**: Define and create the model
- `AttentionHead`: Single attention head
- `MultiHeadAttention`: Combines multiple heads
- `FeedForward`: MLP sublayer
- `TransformerBlock`: Combines attention + feedforward with residuals
- `SimpleLLM`: Full model with embedding layers
- Default config: 256 hidden size, 4 layers, 4 attention heads

**Training Your LLM**: Train the model
- Trains for 5 epochs on the training data
- Logs metrics to Weights & Biases
- Saves a checkpoint after each epoch
- Saves the final model as `simple_llm_final.pt`

**Evaluation and Fine-Tuning**: Evaluate on the validation set
- Calculates perplexity (lower is better)
- Logs to Weights & Biases

**Text Generation**: Generate text from prompts
- Uses temperature control (higher = more random)
- Uses top-k sampling to drop unlikely tokens
- Applies a repetition penalty to tokens already seen

## What Output to Expect

These numbers come from the run saved in `llm.ipynb`. Yours will differ slightly because no random seed is set.

### Training Phase
```
Epoch 1 loss: 6.4358
Epoch 2 loss: 5.6403
Epoch 3 loss: 5.2342
Epoch 4 loss: 4.9229
Epoch 5 loss: 4.6704
```

**Checkpoint files created**:
- `model_checkpoint_epoch_1.pt`
- `model_checkpoint_epoch_2.pt`
- ... (one per epoch)
- `simple_llm_final.pt` (final trained model)

### Evaluation Phase
```
Validation perplexity: 226.31
```

Perplexity measures how well the model predicts the next token. Lower values indicate better performance.

### Generated Text Example
```
Prompt: welcome to the world
Generated: welcome to the world have a stay @-@ team in 2008 , was introduced by English University , the first @-@ year @-@ old school and other clubs in 2010 for an international club named the National League Cup at New York City ...
```

The model picks up the style of Wikipedia text, but the sentences don't make sense. That is expected for a small model trained on a small dataset. The `@-@` marks come from the formatting of WikiText-2.

### Model Information
```
Model parameters: 9821696
```

## How to Use the Output

### Model Checkpoints

**Load a checkpoint**:
```python
checkpoint = torch.load("simple_llm_final.pt")
model.load_state_dict(checkpoint)
model.eval()
```

**For inference/generation**:
```python
prompt = "Your prompt here"
generated_text = generate_text(model, tokenizer, prompt, max_length=100)
print(generated_text)
```

### Text Generation Parameters

Adjust these in the `generate_text()` call:
- `max_length`: Number of new tokens to generate (default: 100). The prompt and new tokens together must fit in 128 tokens, the model's `max_position_embeddings`
- `temperature`: Controls randomness (0.5 = more predictable, 1.0 = normal, 2.0 = very random)

The number of top candidates to sample from is set by `top_k = 50` inside the `generate_text()` function.

**Examples**:
```python
# Conservative, coherent output
generate_text(model, tokenizer, "The future of AI", max_length=100, temperature=0.7)

# Creative, diverse output
generate_text(model, tokenizer, "Once upon a time", max_length=100, temperature=1.5)
```

### Weights & Biases Dashboard

If using wandb, visit https://wandb.ai to:
- Compare training curves across runs
- Track perplexity metrics
- Export data for analysis
- Compare different hyperparameter settings

### Fine-tuning the Model

To adapt the trained model to your domain:
```python
# Load trained weights
model.load_state_dict(torch.load("simple_llm_final.pt"))

# Continue training on custom data with lower learning rate
optimizer = AdamW(model.parameters(), lr=1e-5)
# Run training loop again with your dataset
```

## Configuration & Customization

Edit these parameters in the cell that creates `GPTConfig`, at the end of the Model Architecture section:

```python
config = GPTConfig(
    vocab_size=30000,           # Tokenizer vocabulary size
    hidden_size=256,            # Embedding & model dimension
    num_hidden_layers=4,        # Number of transformer blocks
    num_attention_heads=4,      # Attention heads per layer
    intermediate_size=512,      # FFN hidden size
    max_position_embeddings=128 # Max sequence length
)
```

- **Larger models**: Increase `hidden_size`, `num_hidden_layers`, `intermediate_size`
- **Faster training**: Decrease any of the above, or reduce `num_epochs`
- **Better performance**: Increase everything (requires more GPU memory)

## Troubleshooting

**Out of memory errors**: Reduce `hidden_size`, `intermediate_size`, or batch size (`batch_size=16` in the training cell)

**Slow training**: Ensure CUDA is available (`torch.cuda.is_available()` should return True)

**Poor generation quality**: Train for more epochs, use a larger model, or use lower temperature

## Project Structure

```
Train_Your_LLM/
├── llm.ipynb                    # Main notebook with full pipeline
├── tokenizer/                   # Generated tokenizer files
│   └── tokenizer.json
├── model_checkpoint_epoch_*.pt  # Epoch checkpoints
├── simple_llm_final.pt          # Final trained model
└── README.md                    # This file
```

## Next Steps

1. **Experiment**: Try different architectures or datasets
2. **Scale**: Train on larger datasets or increase model size
3. **Deploy**: Save the model and create an inference API
4. **Optimize**: Implement mixed precision training or quantization
5. **Compare**: Benchmark against existing models like GPT-2

