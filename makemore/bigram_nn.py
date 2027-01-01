import torch
import torch.nn.functional as F
from bigram_count import nll, sample
from data import bigrams, words


def table(W):
    """Softmax of every row of W: the net's 27x27 probability table."""
    counts = W.exp()
    return counts / counts.sum(1, keepdim=True)


def train(xs, ys, steps=1000, lr=50.0, reg=0.01, seed=2147483647, log_every=100):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn((27, 27), generator=g, requires_grad=True)
    xenc = F.one_hot(xs, num_classes=27).float()
    for step in range(steps):
        logits = xenc @ W
        counts = logits.exp()
        p = counts / counts.sum(1, keepdim=True)
        data_loss = -p[torch.arange(len(ys)), ys].log().mean()
        loss = data_loss + reg * (W**2).mean()
        W.grad = None
        loss.backward()
        W.data += -lr * W.grad
        if log_every and step % log_every == 0:
            print(f"step {step:4d}  loss {loss.item():.4f}  nll {data_loss.item():.4f}")
    return W.detach()


if __name__ == "__main__":
    xs, ys = bigrams(words)
    P = table(train(xs, ys))
    print(f"NLL, neural net: {nll(P, xs, ys):.4f}")
    print("samples:", sample(P, torch.Generator().manual_seed(2147483647)))
