<div align="center">

<img src="assets/banner.svg" alt="Project Prometheus: bringing the fire of AI to everyone" width="100%">

<br><br>

[![License: MIT](https://img.shields.io/badge/License-MIT-e5391c?style=flat-square)](LICENSE)
![Python 3](https://img.shields.io/badge/Python-3-ff7a1a?style=flat-square&logo=python&logoColor=white)
![Projects: 6](https://img.shields.io/badge/Projects-6-ffb02e?style=flat-square)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-e5391c?style=flat-square)](#-contributing)

**Small, readable AI projects you can run, take apart and learn from.**

[Projects](#-projects) · [Quick start](#-quick-start) · [Results](#-results) · [Learning path](#-learning-path) · [Contributing](#-contributing)

</div>

---

PROJECT PROMETHEUS is an open-source collection of AI and machine learning projects for students, hobbyists and developers. Each folder stands on its own, from classic models on a CSV file to a GPT-style language model built from scratch.

## 🔥 Projects

| Project | What you'll learn | Built with | Runs on |
|:--|:--|:--|:--|
| 📈 **[Regression](Regression/)** | Compare 5 models that predict a number, such as a house price | scikit-learn | CPU |
| 🩺 **[Classification](Classification/)** | Compare 4 models that predict a category, such as heart disease | scikit-learn | CPU |
| 🧠 **[Neural Network From Scratch](Neural_Network_From_Scratch/)** | Write backpropagation and the Adam optimizer by hand | NumPy | CPU |
| 🔎 **[Basic RAG](RAG_Basic/)** | Answer questions from your own text with a local model | Ollama | CPU or GPU |
| 🎯 **[Fine-Tuning](Finetune/)** | Adapt GPT-2 to a new dataset, then chat with it | Transformers | GPU recommended |
| 🏗️ **[Train Your LLM](Train_Your_LLM/)** | Build a tokenizer and a GPT-style model, then train it | PyTorch | GPU recommended |

## ⚡ Quick start

Get the code:

```bash
git clone https://github.com/Debkumar-Baksi/PROJECT_PROMETHEUS.git
cd PROJECT_PROMETHEUS
```

New here? Start with the neural network. It needs no GPU, no account and no dataset download:

```bash
cd Neural_Network_From_Scratch
pip install -r requirements.txt
python neural_network.py
```

<details>
<summary><b>📈 Regression</b></summary>
<br>

```bash
cd Regression
pip install pandas numpy scikit-learn matplotlib seaborn
python Regression.py
```

When asked, enter `Housing.csv` as the file and `price` as the target column.

</details>

<details>
<summary><b>🩺 Classification</b></summary>
<br>

```bash
cd Classification
pip install pandas numpy scikit-learn matplotlib seaborn
python classification.py
```

When asked, enter `Heart_Disease_Prediction.csv` as the file and `Heart Disease` as the target column.

</details>

<details>
<summary><b>🔎 Basic RAG</b></summary>
<br>

Needs Python 3.12 or newer, and [Ollama](https://ollama.com) installed and running.

```bash
cd RAG_Basic
pip install ollama
ollama pull all-minilm:latest
ollama pull ibm/granite3.1-moe:1b
python rag.py
```

The sample data is a list of cat facts. Replace `data.txt` with your own text, one fact per line.

</details>

<details>
<summary><b>🎯 Fine-Tuning</b></summary>
<br>

```bash
cd Finetune
pip install torch transformers datasets accelerate
python finetune.py
```

The model and dataset are set near the top of `finetune.py`. Type `exit` to leave the chat.

</details>

<details>
<summary><b>🏗️ Train Your LLM</b></summary>
<br>

```bash
cd Train_Your_LLM
pip install notebook torch numpy transformers datasets tokenizers wandb tqdm matplotlib
jupyter notebook llm.ipynb
```

Run the cells from top to bottom. The notebook logs to [Weights & Biases](https://wandb.ai). To run it without an account, set the environment variable `WANDB_MODE=offline` before you start Jupyter.

</details>

## 📊 Results

These come from the runs saved in this repository.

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

## 🧭 Learning path

```mermaid
flowchart LR
    A[Regression] --> B[Classification]
    B --> C[Neural Network<br>From Scratch]
    C --> D[Train Your LLM]
    D --> E[Fine-Tuning]
    E --> F[Basic RAG]
```

Follow it in order, or jump to whatever interests you. No project depends on another.

## 🤝 Contributing

Contributions of every size are welcome: code, documentation, bug reports, tutorials and ideas.

1. Fork the repository.
2. Create a branch: `git checkout -b my-change`
3. Make your changes.
4. Open a pull request.

**Adding a project?** Give it its own folder with a README, list what it needs to run, and only report results from real runs.

Found a bug or have an idea? [Open an issue](https://github.com/Debkumar-Baksi/PROJECT_PROMETHEUS/issues).

## 💡 Principles

- **Open by default.** Code, experiments and results are public.
- **Learn by building.** The best way to understand AI is to build it.
- **Reproducible.** Others should be able to run it and check the claims.
- **Accessible.** You don't need a PhD or a data center to start.

<details>
<summary><b>Why "Prometheus"?</b></summary>
<br>

In Greek mythology, Prometheus stole fire from the gods and gave it to humanity. Fire stood for knowledge, technology and progress. This project has the same idea: the fire of AI should belong to everyone.

</details>

## 📄 License

Released under the [MIT License](LICENSE).

<div align="center">
<br>

**If this helped you learn something, consider giving it a ⭐**

</div>
