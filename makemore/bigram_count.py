import torch
from data import bigrams, words


def count_table(xs, ys):
    """N[i, j] = how many times char j came right after char i."""
    N = torch.zeros((27, 27), dtype=torch.int32)
    for x, y in zip(xs.tolist(), ys.tolist()):
        N[x, y] += 1
    return N


def probs(N, smoothing=1):
    """Each row of counts divided by its own total, so every row sums to 1."""
    P = (N + smoothing).float()
    return P / P.sum(1, keepdim=True)


if __name__ == "__main__":
    xs, ys = bigrams(words)
    N = count_table(xs, ys)
    print(f"{len(words)} names, {len(xs)} bigrams")
    print("row sums:", probs(N).sum(1)[:3].tolist())
