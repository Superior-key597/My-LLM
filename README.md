# My LLM — From-Scratch Language Model

A from-scratch implementation of a **transformer-based language model**.
No HuggingFace, no pretrained weights — just mathematics, linear algebra, and code.

## 🚀 Why This Project?

This project was built to deeply understand how large language models (LLMs) actually work internally, without relying on high-level ML frameworks.

Key goals:
- **From Scratch** – Built entirely using raw NumPy and manual math
- **BPE Tokenizer** – Implemented Byte Pair Encoding, the same tokenization method used by GPT
- **Self-Attention** – Coded the Query, Key, Value attention mechanism by hand
- **Transformer Encoder** – Assembled a full encoder block with residual connections
- **Manual Backpropagation** – Explicit chain rule and gradient computation across 4 layers
- **He Initialization** – Proper weight initialization for deep network stability
- **Visualization** – Loss curve plotting with Matplotlib

## 🎯 When to Use This Project
- You want to understand how transformers and attention work at a mathematical level
- You want to see how BPE tokenization breaks words into subword tokens
- You want to see how backpropagation and gradient descent work under the hood

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/Superior-key597/My-LLM.git
cd My-LLM
pip install numpy matplotlib torch
```

### 2. Setup Dataset

This project uses a plain text file as its training corpus.

- Place your `.txt` file (e.g. `RWagner.txt`) on your Desktop
- Update the file path in `main.py` if needed

### 3. Run

```bash
python main.py
python bigram.py
```

## 🛠️ Features & Tech Stack

**Core Engine:** Python 3.x, NumPy  
**Tokenization:** Custom BPE (Byte Pair Encoding)  
**Deep Learning:** PyTorch (bigram model)  
**Visualization:** Matplotlib  

### Architecture (`main.py`)

- **Tokenizer:** BPE with 65 merge operations
- **Embeddings:** 8-dimensional learned vectors
- **Attention:** Scaled dot-product self-attention (Q, K, V)
- **Encoder:** Transformer block with residual connections + feedforward network
- **Network:** 4-layer MLP with ReLU activations
- **Output:** Softmax probabilities over full vocabulary

### Techniques

- Activation: ReLU (hidden), Softmax (output)
- Optimization: Manual Gradient Descent
- Loss: Categorical Cross-Entropy
- Initialization: He Uniform



## 📂 Project Structure

```text
My-LLM/
├── main.py           # Full transformer-based LLM pipeline
│                     #   → BPE tokenizer, embeddings, self-attention,
│                     #     transformer encoder, 4-layer MLP, backprop
├── bigram.py         # Character-level bigram model (PyTorch)
│                     #   → One-hot encoding, weight matrix, gradient descent
└── README.md
```



## 📄 File Breakdown

### `main.py` — Transformer LLM Pipeline

| Component                   | What It Does                                              |
|-----------------------------|-----------------------------------------------------------|
| `relu` / `softmax`          | Activation functions written from scratch                 |
| `cross_entropy`             | Loss function to measure prediction error                 |
| `he_uniform`                | Smart weight initialization for stable training           |
| `get_stats` / `merge_vocab` | BPE tokenizer — finds and merges frequent character pairs |
| `apply_BPE`                 | Applies learned merges to tokenize any new word           |
| `embed_text`                | Converts text into numerical embedding vectors            |
| `attention`                 | Scaled dot-product self-attention (Q × Kᵀ / √d)           |
| `transformer_encoder`       | Full encoder block: attention + residual + feedforward    |
| Training loop               | 1500-epoch backprop through 4 layers with gradient descent|

### `bigram.py` — Character-Level Starter Model

| Component                | What It Does                                              |
|--------------------------|-----------------------------------------------------------|
| Character tokenizer      | Maps each unique character to an integer ID               |
| One-hot encoding         | Converts character IDs into binary vectors                |
| Weight matrix `W`        | Learns character-to-character transition probabilities    |
| Training loop            | 100 epochs of cross-entropy loss + gradient descent       |
| Prediction               | Given a character, predicts the most likely next one      |

## 🧠 What I Learned

- How backpropagation works at a mathematical level across multiple layers
- How BPE tokenization breaks words into subword pieces
- How self-attention uses Q, K, V matrices to find relationships between tokens
- How transformer encoder blocks combine attention, residual connections, and feedforward layers

## 🔮 What's Next

- [ ] Add **multi-head attention** instead of single-head
- [ ] Implement **positional encoding** so the model understands word order
- [ ] Make the model **generate text** token by token
- [ ] Train on a **bigger dataset** for better results
- [ ] Add **layer normalization** for more stable training

## 👤 Author
High school student learning artificial intelligence and machine learning from the ground up.
