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
- Weights & Biases account (optional, for experiment tracking)

### Setup

1. **Install dependencies**:
   ```bash
   uv pip install torch numpy transformers datasets tokenizers wandb tqdm matplotlib
   ```

2. **Run the notebook**:
   - Open `llm.ipynb` in Jupyter/VS Code
   - Execute cells sequentially from top to bottom

### Execution Steps

**Cell 1-2**: Install and verify dependencies

**Cell 3-4**: Import all required packages

**Cell 5-6**: Load WikiText-2 dataset
- Downloads and prepares the training/validation splits
- Prints sample training data

**Cell 7-9**: Build and train the ByteLevelBPE tokenizer
- Creates vocabulary of 30,000 tokens
- Saves tokenizer to `tokenizer/` directory

**Cell 10-11**: Process and tokenize the entire dataset
- Pads sequences to max_length=128 tokens
- Converts to PyTorch format

**Cell 12-15**: Define model architecture
- `AttentionHead`: Single attention head
- `MultiHeadAttention`: Combines multiple heads
- `FeedForward`: MLP sublayer
- `TransformerBlock`: Combines attention + feedforward with residuals
- `SimpleLLM`: Full model with embedding layers

**Cell 16-17**: Instantiate model and check parameter count
- Default config: 256 hidden size, 4 layers, 4 attention heads
- Adjust hyperparameters here for different model sizes

**Cell 18-19**: Train the model
- Trains for 5 epochs on training data
- Logs metrics to Weights & Biases
- Saves checkpoint after each epoch
- Final model saved as `simple_llm_final.pt`

**Cell 20-21**: Evaluate on validation set
- Calculates perplexity (lower is better)
- Logs to wandb

**Cell 22-23**: Generate text from prompts
- Uses temperature control (higher = more random)
- Top-k sampling to reduce unlikely tokens
- Prevents repetition by suppressing previously seen tokens

## What Output to Expect

### Training Phase
```
Epoch 1: loss: 5.2345
Epoch 2: loss: 4.1234
Epoch 3: loss: 3.5678
Epoch 4: loss: 3.2345
Epoch 5: loss: 3.0123
```

**Checkpoint files created**:
- `model_checkpoint_epoch_1.pt`
- `model_checkpoint_epoch_2.pt`
- ... (one per epoch)
- `simple_llm_final.pt` (final trained model)

### Evaluation Phase
```
Validation perplexity: 45.23
```

Perplexity measures how well the model predicts the next token. Lower values indicate better performance.

### Generated Text Example
```
Prompt: "welcome to the world"
Generated: "welcome to the world of technology and innovation, the most important thing is to understand 
the world and how it works. The world is a complex system that requires careful analysis..."
```

### Model Information
```
Model parameters: 2,571,264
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
generated_text = generate_text(model, tokenizer, prompt, max_length=200)
print(generated_text)
```

### Text Generation Parameters

Adjust these in the `generate_text()` call:
- `max_length`: Number of tokens to generate (default: 100)
- `temperature`: Controls randomness (0.5 = deterministic, 1.0 = normal, 2.0 = very random)
- `top_k`: Number of top candidates to sample from (50 recommended)

**Examples**:
```python
# Conservative, coherent output
generate_text(model, tokenizer, "The future of AI", max_length=100, temperature=0.7)

# Creative, diverse output
generate_text(model, tokenizer, "Once upon a time", max_length=150, temperature=1.5)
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

Edit these parameters in Cell 17 to experiment:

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

**Out of memory errors**: Reduce `hidden_size`, `intermediate_size`, or batch size (16 in Cell 18)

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

