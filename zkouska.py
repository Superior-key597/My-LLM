import math
import numpy as np
from collections import Counter
import re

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

def apply_BPE(word, merges):
    symbols = list(word)

    for a, b in merges:
        i = 0
        while i < len(symbols) - 1:
            if symbols[i] == a and symbols[i + 1] == b:
                symbols[i : i+2] = [a + b]
            else:
                i += 1

    return symbols

def he_uniform(n_in, n_out):
    limit = np.sqrt(6 / n_in)
    return np.random.uniform(-1, 1, size=(n_out, n_in))

with open("C:/Users/neyma/Desktop/RWagner.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

text = re.sub(r"[^a-z\s]", "", text)
corpus = text.split()
vocab = {" ".join(w): 1 for w in corpus}

num_merges = 500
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

token2id = {t: i for i, t in enumerate(sorted(tokens), start = 1)}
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
W1 = he_uniform(embedding_dim, 3)

context_size = 8
X = []
Y = []

for i in range(len(token_ids) - context_size):
    X.append(token_ids[i:i + context_size])
    Y.append(token_ids[i + context_size])


for i in range(5):
    print("Input IDs :", X[i])
    print("Target ID:", Y[i])
    print()