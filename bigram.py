import torch
import torch.nn.functional as F

text = "Cristiano"
chars = sorted(list(set(text)))
vocab_size = len(chars)

stoi = {c : i for i, c in enumerate(chars)}
itos = {i : c for i, c in enumerate(chars)}

x_str = text[:-1]
y_str = text[1:]

X = torch.tensor([stoi[c] for c in x_str])
Y = torch.tensor([stoi[c] for c in y_str])
W = torch.randn((vocab_size, vocab_size), requires_grad=True)

learning_rate = 5.0
epochs = 100

for epoch in range(epochs):
    x_one_hot = F.one_hot(X, num_classes=vocab_size).float()

    logits = x_one_hot @ W

    loss = F.cross_entropy(logits, Y)

    loss.backward()

    with torch.no_grad():
        W -= learning_rate * W.grad

        W.grad.zero_()

    if epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Loss: {loss.item():.4f}")

with torch.no_grad():
    for c in x_str:
        idx = torch.tensor([stoi[c]])
        x_encoded = F.one_hot(idx, num_classes=vocab_size).float()
        logits = x_encoded @ W
        predicted_idx = logits.argmax().item()
        print(f"Input: {c} -> Predicted: {itos[predicted_idx]}")
