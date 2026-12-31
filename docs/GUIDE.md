# Project Prometheus Code Guide

This guide explains the architecture, operational workflow, configuration parameters, and inputs/outputs across the projects in this repository.

---

## 1. Regression (`Regression/Regression.py`)

### How It Works
1. Reads a CSV file interactively and isolates numeric and categorical columns.
2. Builds a preprocessing pipeline using `ColumnTransformer`:
   - Numeric features: imputed with median values (`SimpleImputer`) and scaled (`StandardScaler`).
   - Categorical features: imputed with most frequent values (`SimpleImputer`) and one-hot encoded (`OneHotEncoder`).
3. Splits data into training (80%) and testing (20%) sets.
4. Evaluates five regression models: Linear Regression, Ridge, Lasso, Random Forest Regressor, and Gradient Boosting Regressor.
5. Selects the model with the highest R² score and serializes the complete pipeline into a `.pkl` file.
6. Reloads the saved model to run an evaluation on the test set and generates diagnostic plots.

### Key Modules and Dependencies
- `pandas`, `numpy`: Data manipulation and array operations.
- `sklearn.pipeline.Pipeline`, `sklearn.compose.ColumnTransformer`: Preprocessing and model chaining.
- `sklearn.linear_model.LinearRegression`, `Ridge`, `Lasso`: Linear models.
- `sklearn.ensemble.RandomForestRegressor`, `GradientBoostingRegressor`: Tree-based ensemble models.
- `sklearn.metrics`: `r2_score`, `mean_absolute_error`, `mean_squared_error`.
- `matplotlib.pyplot`, `seaborn`: Visualization generation.

### Inputs and Outputs
- **Inputs**:
  - File path to tabular CSV (e.g., `Housing.csv`).
  - Target column name specified via CLI input (e.g., `price`).
- **Outputs**:
  - Serialized model: `best_regression_model_<ModelName>.pkl`.
  - Visualizations in `regression_plots/`:
    - `actual_vs_predicted.png`: Scatter plot comparing true values against predictions with ideal reference line.
    - `residual_distribution.png`: Histogram and KDE of prediction residuals.
    - `residuals_vs_predictions.png`: Residual variance across predicted values.
    - `model_comparison.png`: Bar chart of R² scores across evaluated models.

---

## 2. Classification (`Classification/classification.py`)

### How It Works
1. Reads a CSV dataset and extracts feature types (numeric vs. categorical).
2. Constructs numeric (median imputation, standard scaling) and categorical (most frequent imputation, one-hot encoding) preprocessing pipelines.
3. Splits data using an 80/20 train/test split with label stratification (`stratify=y`).
4. Trains four classification models: Logistic Regression, Random Forest Classifier, Gradient Boosting Classifier, and Support Vector Classifier (SVC).
5. Tracks performance using weighted F1 score to determine the best model.
6. Saves the highest-performing pipeline to a `.pkl` file, re-evaluates the saved pipeline on test data, and generates performance charts.

### Key Modules and Dependencies
- `sklearn.linear_model.LogisticRegression`: Maximum iterations set to 5000.
- `sklearn.ensemble.RandomForestClassifier`, `GradientBoostingClassifier`: Ensemble classifiers.
- `sklearn.svm.SVC`: Support vector machine configured with `probability=True`.
- `sklearn.metrics`: `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`.
- `matplotlib.pyplot`, `seaborn`: Plot generation.

### Inputs and Outputs
- **Inputs**:
  - Path to CSV file (e.g., `Heart_Disease_Prediction.csv`).
  - Target column name specified via CLI input (e.g., `Heart Disease`).
- **Outputs**:
  - Serialized model: `best_classification_model_<ModelName>.pkl`.
  - Visualizations in `classification_plots/`:
    - `confusion_matrix.png`: Heatmap of true vs. predicted class counts.
    - `model_comparison.png`: Comparison of model F1 scores.
    - `accuracy_comparison.png`: Comparison of model accuracy scores.

---

## 3. Neural Network From Scratch (`Neural_Network_From_Scratch/neural_network.py`)

### How It Works
Implements a fully-connected multilayer perceptron with an Adam optimizer using only NumPy. Scikit-learn is restricted to loading and splitting the dataset.

### Core Classes and Functions
- `Linear`:
  - Computes affine transformation: `x @ W + b`.
  - Initialized with He normal distribution: `W ~ N(0, sqrt(2 / in_size))`.
  - `backward(grad)` computes `dW = x.T @ grad`, `db = grad.sum(axis=0)`, returning downstream gradient `grad @ W.T`.
- `ReLU`:
  - Forward: `y = max(0, x)`.
  - Backward: Passes gradient through non-zero activations (`grad * (x > 0)`).
- `softmax(logits)`: Computes stable probabilities by subtracting maximum logit values.
- `cross_entropy(logits, y)`: Computes mean categorical cross-entropy loss and the initial logit gradient `(probs - 1) / n`.
- `NeuralNetwork`:
  - Manages sequential layers (`Linear` + `ReLU`).
  - Implements `forward(x)`, `backward(grad)`, `params()`, `grads()`, `predict(x)`, and serialization (`save`/`load`).
- `Adam`:
  - Implements first (`m`) and second (`v`) moment tracking with bias correction.
  - Applies L2 weight decay to parameter matrices (`p.ndim > 1`) and adjusts parameters by step size.
- `gradient_check(x, y, eps=1e-5, samples=20)`:
  - Verifies analytical gradients against centered finite difference approximations: `(f(x + eps) - f(x - eps)) / (2 * eps)`.
- `train(model, x_train, y_train, x_val, y_val)`:
  - Shuffles training indices each epoch and iterates through mini-batches.
  - Saves network parameters when validation loss reaches a new minimum.

### Configuration
- `SEED = 42`
- `HIDDEN_SIZES = [64, 32]`
- `EPOCHS = 40`
- `BATCH_SIZE = 32`
- `LEARNING_RATE = 1e-3`
- `WEIGHT_DECAY = 1e-4`

### Inputs and Outputs
- **Inputs**: 8x8 handwritten digit images from `sklearn.datasets.load_digits` (pixel values scaled by 1/16.0; split 70% train, 15% validation, 15% test).
- **Outputs**:
  - Model weights: `digits_model.npz`.
  - Visualizations in `neural_network_plots/`:
    - `loss_curve.png`: Training vs. validation loss across epochs.
    - `confusion_matrix.png`: Test set prediction distribution across 10 classes.
    - `sample_predictions.png`: Visual grid of sample digits with predicted and true labels.

---

## 4. Basic RAG (`RAG_Basic/rag.py`)

### How It Works
1. Reads source text facts from `data.txt` line by line.
2. Generates text embeddings for each line using Ollama's embedding endpoint and stores them in an in-memory list (`VECTOR_DB`).
3. Accepts a user query, embeds it, and computes cosine similarities between query and stored vector entries.
4. Retrieves top 3 most similar text chunks.
5. Formats chunks into an instruction prompt that restricts context to retrieved knowledge.
6. Queries the local Ollama LLM with streaming enabled to print responses token-by-token.

### Functions
- `add_chunk_to_database(chunk)`: Extracts embedding array via `ollama.embed` and stores `(chunk, embedding)`.
- `cosine_similarity(a, b)`: Calculates `(a · b) / (||a|| * ||b||)`.
- `retrieve(query, top_n=3)`: Sorts context by descending similarity score and returns the top `top_n` items.

### Configuration
- `EMBEDDING_MODEL = 'all-minilm:latest'`
- `LANGUAGE_MODEL = 'ibm/granite3.1-moe:1b'`

### Inputs and Outputs
- **Inputs**:
  - `data.txt`: Knowledge base text file.
  - Interactive CLI user question input.
- **Outputs**:
  - Retrieved chunks with similarity scores.
  - Real-time streaming chatbot response to standard output.

---

## 5. Fine-Tuning (`Finetune/finetune.py`)

### How It Works
1. Loads a base model (`openai-community/gpt2`) and conversational dataset (`starhopp3r/TinyChat`).
2. Tokenizes text up to 1024 tokens with truncation.
3. Uses Hugging Face's `Trainer` and `DataCollatorForLanguageModeling` for causal language modeling (`mlm=False`).
4. Runs training for 1 epoch and exports weights and tokenizer to `./my_model`.
5. Loads the trained checkpoint onto available hardware (`cuda` or `cpu`) and enters an interactive CLI chat loop formatted with `[INST]` instructions.

### Configuration
- `MODEL = "openai-community/gpt2"`
- `OUT = "./my_model"`
- `max_length = 1024`
- `num_train_epochs = 1`
- `per_device_train_batch_size = 4`
- `fp16 = torch.cuda.is_available()`
- Generation: `max_new_tokens=100`, `do_sample=True`, `temperature=0.7`, `top_p=0.9`

### Inputs and Outputs
- **Inputs**: Dataset `starhopp3r/TinyChat` from Hugging Face Hub; interactive console user input.
- **Outputs**: Serialized fine-tuned model and tokenizer in `./my_model/`; generated text responses in the CLI.

---

## 6. Train Your LLM (`Train_Your_LLM/llm.ipynb`)

### How It Works
1. **Data**: Loads raw text from `wikitext` (`wikitext-2-raw-v1`).
2. **Tokenizer**: Trains a `ByteLevelBPETokenizer` with vocabulary size 30,000, saving output artifacts into `tokenizer/` (`tokenizer.json`, `vocab.json`, `merges.txt`).
3. **Dataset Processing**: Wraps files in `PreTrainedTokenizerFast`, pads/truncates sequences to 128 tokens, and sets format to PyTorch tensors.
4. **Model Architecture**:
   - `AttentionHead`: Projects inputs to Q, K, V dimensions, applies causal upper-triangular masking (`torch.triu`), and computes scaled dot-product attention.
   - `MultiHeadAttention`: Parallel attention heads concatenated and projected linearly.
   - `FeedForward`: Two-layer MLP with intermediate expansion, GELU activation, and dropout.
   - `TransformerBlock`: LayerNorm applied before attention and feed-forward sublayers with residual addition.
   - `GPTConfig`: Configurable parameters for layers, heads, hidden dimensions, and context size.
   - `SimpleLLM`: Manages token and learnable position embeddings, passes representations through stacked `TransformerBlock` instances, final LayerNorm, and computes vocabulary logits using tied token embedding weights.
5. **Training**:
   - Uses causal next-token cross-entropy loss by shifting logits `outputs[:, :-1, :]` and target labels `input_ids[:, 1:]`.
   - Ignores padding tokens via `ignore_index=tokenizer.pad_token_id`.
   - Uses `AdamW` optimizer (`lr=3e-4`) across 5 epochs, logging loss to Weights & Biases (`wandb`).
   - Exports epoch checkpoints `model_checkpoint_epoch_<n>.pt` and `simple_llm_final.pt`.
6. **Evaluation**:
   - Calculates total summed cross-entropy loss over non-pad validation tokens and reports perplexity via `torch.exp(loss / total_tokens)`.
7. **Generation (`generate_text`)**:
   - Autoregressively generates tokens using top-k filtering (`top_k=50`), repetition penalty scaling on existing prompt tokens (`/= 1.2`), and multinomial sampling.
