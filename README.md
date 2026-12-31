<div align="center">

<img src="assets/banner.svg" alt="Project Prometheus: bringing the fire of AI to everyone" width="100%">

<br><br>

[![License: MIT](https://img.shields.io/badge/License-MIT-e5391c?style=flat-square)](LICENSE)
![Python 3](https://img.shields.io/badge/Python-3-ff7a1a?style=flat-square&logo=python&logoColor=white)
![Projects: 6](https://img.shields.io/badge/Projects-6-ffb02e?style=flat-square)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-e5391c?style=flat-square)](#contributing)

**Small, readable AI projects you can run, take apart and learn from.**

[Projects](#projects) · [Quick start](#quick-start) · [Results](#results) · [Documentation](docs/GUIDE.md) · [Learning path](#learning-path) · [Contributing](#contributing)

</div>

---

PROJECT PROMETHEUS is an open-source initiative and collection of AI and machine learning projects designed to make AI training, research, and development accessible to anyone with a computer. Each project folder is self-contained, ranging from standard tabular models to a GPT-style language model built from scratch.

## Projects

| Project | What you'll learn | Built with | Runs on |
|:--|:--|:--|:--|
| [Regression](Regression/) | Compare 5 models that predict a number, such as a house price | scikit-learn | CPU |
| [Classification](Classification/) | Compare 4 models that predict a category, such as heart disease | scikit-learn | CPU |
| [Neural Network From Scratch](Neural_Network_From_Scratch/) | Write backpropagation and the Adam optimizer by hand | NumPy | CPU |
| [Basic RAG](RAG_Basic/) | Answer questions from your own text with a local model | Ollama | CPU or GPU |
| [Fine-Tuning](Finetune/) | Adapt GPT-2 to a new dataset, then chat with it | Transformers | GPU recommended |
| [Train Your LLM](Train_Your_LLM/) | Build a tokenizer and a GPT-style model, then train it | PyTorch | GPU recommended |

## Documentation

For an in-depth breakdown of how the code works, architecture details, model configurations, and inputs/outputs for all projects, see [docs/GUIDE.md](docs/GUIDE.md).

## Quick start

Get the code:

```bash
git clone https://github.com/Debkumar-Baksi/PROJECT_PROMETHEUS.git
cd PROJECT_PROMETHEUS
```

### Neural Network From Scratch

Requires no GPU, external accounts, or dataset downloads:

```bash
cd Neural_Network_From_Scratch
pip install -r requirements.txt
python neural_network.py
```

### Regression

```bash
cd Regression
pip install pandas numpy scikit-learn matplotlib seaborn
python Regression.py
```

When prompted, enter `Housing.csv` as the file path and `price` as the target column.

### Classification

```bash
cd Classification
pip install pandas numpy scikit-learn matplotlib seaborn
python classification.py
```

When prompted, enter `Heart_Disease_Prediction.csv` as the file path and `Heart Disease` as the target column.

### Basic RAG

Requires Python 3.12 or newer and [Ollama](https://ollama.com) running:

```bash
cd RAG_Basic
pip install ollama
ollama pull all-minilm:latest
ollama pull ibm/granite3.1-moe:1b
python rag.py
```

The sample data is stored in `data.txt`. Replace it with your own text, one fact per line.

### Fine-Tuning

```bash
cd Finetune
pip install torch transformers datasets accelerate
python finetune.py
```

The base model and dataset are defined near the top of `finetune.py`. Enter `exit` in the chat prompt to quit.

### Train Your LLM

```bash
cd Train_Your_LLM
pip install notebook torch numpy transformers datasets tokenizers wandb tqdm matplotlib
jupyter notebook llm.ipynb
```

Run the notebook cells sequentially. The notebook logs to [Weights & Biases](https://wandb.ai). To run offline without an account, set `WANDB_MODE=offline` before starting Jupyter.

## Results

Results from repository runs:

| Project | Result |
|:--|:--|
| Classification | 85.2% test accuracy on heart disease (54 patients) |
| Neural Network From Scratch | 97.8% test accuracy on handwritten digits (270 images) |
| Train Your LLM | Validation perplexity of 226 after 5 epochs, with 9.8M parameters |

<div align="center">
<table>
<tr>
<td align="center" width="50%"><img src="Neural_Network_From_Scratch/neural_network_plots/sample_predictions.png" alt="Ten handwritten digits with the predicted and true labels"><br><sub><b>Neural network:</b> digit predictions</sub></td>
<td align="center" width="50%"><img src="Regression/regression_plots/actual_vs_predicted.png" alt="Scatter plot of actual and predicted house prices"><br><sub><b>Regression:</b> actual and predicted house prices</sub></td>
</tr>
</table>
</div>

> [!NOTE]
> These are learning projects. The heart disease model is not medical advice, and the language model is far too small to be a useful assistant.

## Project layout

```text
PROJECT_PROMETHEUS/
├── assets/
│   └── banner.svg
├── Classification/
│   ├── Heart_Disease_Prediction.csv
│   ├── README.md
│   ├── best_classification_model_LogisticRegression.pkl
│   ├── classification.py
│   └── classification_plots/
├── Finetune/
│   ├── README.md
│   └── finetune.py
├── Neural_Network_From_Scratch/
│   ├── README.md
│   ├── digits_model.npz
│   ├── neural_network.py
│   ├── requirements.txt
│   └── neural_network_plots/
├── RAG_Basic/
│   ├── data.txt
│   └── rag.py
├── Regression/
│   ├── Housing.csv
│   ├── README.md
│   ├── best_regression_model_GradientBoosting.pkl
│   ├── Regression.py
│   └── regression_plots/
├── Train_Your_LLM/
│   ├── README.md
│   └── llm.ipynb
├── tokenizer/
│   ├── merges.txt
│   ├── tokenizer.json
│   └── vocab.json
└── LICENSE
```

## Learning path

```mermaid
flowchart LR
    A[Regression] --> B[Classification]
    B --> C[Neural Network<br>From Scratch]
    C --> D[Train Your LLM]
    D --> E[Fine-Tuning]
    E --> F[Basic RAG]
```

Projects are standalone and can be completed in any order.

## Contributing

Contributions are welcome: code, documentation, bug reports, tutorials, and ideas.

1. Fork the repository.
2. Create a branch: `git checkout -b my-change`
3. Make your changes.
4. Open a pull request.

When adding a project, include a standalone directory, a README with dependency instructions, and real run metrics.

To report a bug or suggest an idea, [open an issue](https://github.com/Debkumar-Baksi/PROJECT_PROMETHEUS/issues).

## Principles

- **Open by default.** Code, experiments, and results are public.
- **Learn by building.** Direct implementation for conceptual understanding.
- **Reproducible.** Claims can be verified locally.
- **Accessible.** Designed to run on accessible hardware without enterprise infrastructure.

<details>
<summary><b>Why "Prometheus"?</b></summary>
<br>

In Greek mythology, Prometheus stole fire from the gods and gave it to humanity. Fire stood for knowledge, technology and progress. This project has the same idea: the fire of AI should belong to everyone.

</details>

## License

Released under the [MIT License](LICENSE).
