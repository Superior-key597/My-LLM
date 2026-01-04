import numpy as np
import math
import random
import matplotlib.pyplot as plt
from collections import Counter
import re

def relu(x):
    return np.maximum(0, x)

def relu_derivative(x):
    return (x > 0).astype(float)

def softmax(zs):
    zs -= np.max(zs)
    exp_z = np.exp(zs)
    return exp_z / np.sum(exp_z)

def cross_entropy(predicted, target):
    eps = 1e-15
    predicted = np.clip(predicted, eps, 1 - eps)
    return -np.sum(target * np.log(predicted))

def he_uniform(n_in, n_out):
    limit = np.sqrt(6 / n_in)
    return np.random.uniform(-limit, limit, size=(n_out, n_in))

def get_stats(vocab):
    pairs = Counter()
    for word, freq in vocab.items():
        symbols = word.split()
        for i in range((len(symbols) - 1)):
            pairs[(symbols[i], symbols[i + 1])] += freq
    return pairs

def merge_vocab(pair, vocab_in):
    vocab_out = {}
    bigram = " ".join(pair)
    replacement = "".join(pair)
    for word in vocab_in:
        new_word = word.replace(bigram, replacement)
        vocab_out[new_word] = vocab_in[word]
    return vocab_out

def apply_BPE(word, merges):
    symbols = list(word)
    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i+1] == b:
                symbols[i : i+2] = [a + b]
            else:
                i += 1
    return symbols

def embed_text(text):
    words = text.lower().split()
    all_ids = []

    for w in words:
        symbols = apply_BPE(w, merges)
        for s in symbols:
            if s in token2id:
                all_ids.append(token2id[s])
    if not all_ids:
        return np.zeros((0, embedding_dim))
    
    return embedding_matrix[all_ids]

def attention(Q, K, V):
    dk = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(dk)
    weights = softmax(scores)
    return weights @ V

def transformer_encoder(x, Wq, Wk, Wv, Wff1, bff1, Wff2, bff2):
    Q = x @ Wq.T
    K = x @ Wk.T
    V = x @ Wv.T

    attn_out = attention(Q, K, V)

    x2 = x + attn_out

    h = relu(x2 @ Wff1.T + bff1)
    ff_out = h @ Wff2.T + bff2
    
    return x2 + ff_out

with open("C:/Users/neyma/Desktop/RWagner.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

text = re.sub(r"[^a-z\s]", "", text)
corpus = text.split()
vocab = {" ".join(w): 1 for w in corpus}

num_merges = 65
merges = []

for i in range(num_merges):
    pairs = get_stats(vocab)
    if not pairs:
        break
    best_pair = max(pairs, key=pairs.get)
    merges.append(best_pair)
    vocab = merge_vocab(best_pair, vocab)

tokens = set()
for word in vocab:
    for sym in word.split():
        tokens.add(sym)

token2id = {t: i for i, t in enumerate(sorted(tokens), start=1)}
vocab_size = len(token2id) + 1

token_ids = []

for word in corpus:
    symbols = apply_BPE(word, merges)
    for s in symbols:
        if s in token2id:
            token_ids.append(token2id[s])

embedding_dim = 8
embedding_matrix = np.random.uniform(-0.1, 0.1, size=(vocab_size, embedding_dim))

user_text = "music and drama"
x = embed_text(user_text)

context_size = 8
X = []
Y =[]

for i in range(len(token_ids) - context_size):
    X.append(token_ids[i:i + context_size])
    Y.append(token_ids[i + context_size])

np.random.seed(42)
input_size = embedding_dim
hidden_size = 8
output_size = vocab_size
lr = 0.1
epochs = 1500

target = np.array([1, 0, 0])

W1 = he_uniform(input_size, 3); b1 = np.zeros(3)
W2 = he_uniform(3, 8); b2 = np.zeros(8)
W3 = he_uniform(8, 6); b3 = np.zeros(6)
W4 = he_uniform(6, output_size); b4 = np.zeros(output_size)

losses = []

for epoch in range(1, epochs + 1):

    z1 = W1.dot(x) + b1; a1 = relu(z1)
    z2 = W2.dot(a1) + b2; a2 = relu(z2)
    z3 = W3.dot(a2) + b3; a3 = relu(z3)
    z4 = W4.dot(a3) + b4; y_hat = softmax(z4)

    loss = cross_entropy(y_hat, target)
    losses.append(loss)

    delta_output = y_hat - target
    dW4 = np.outer(delta_output, a3); db4 = delta_output

    delta3 = W4.T.dot(delta_output) * relu_derivative(z3)
    dW3 = np.outer(delta3, a2); db3 = delta3

    delta2 = W3.T.dot(delta3) * relu_derivative(z2)
    dW2 = np.outer(delta2, a1); db2 = delta2

    delta1 = W2.T.dot(delta2) * relu_derivative(z1)
    dW1 = np.outer(delta1, x); db1 = delta1

    W4 -= lr * dW4; b4 -= lr * db4
    W3 -= lr * dW3; b3 -= lr * db3
    W2 -= lr * dW2; b2 -= lr * db2
    W1 -= lr * dW1; b1 -= lr * db1

    if epoch % 100 == 0 or epoch == 1:
        print(f"Epoch {epoch:4d} | Loss: {loss:.8f} | Output: {[round(p,4) for p in y_hat]}")

print("Inputs:", x)
print("Output layer weights:", W2)
print("Raw output scores (z2):", z2)
print("Softmax probabilities:", y_hat)
print("Target:", target)
print("Cross-entropy loss:", loss)

plt.figure(figsize=(6, 4))
plt.plot(losses)
plt.title("Loss over epochs")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.grid(True)
plt.show()