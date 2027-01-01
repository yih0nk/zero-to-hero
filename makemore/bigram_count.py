import torch
from data import bigrams, itos, words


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


def nll(P, xs, ys):
    """Average of -log(probability the model gave to the char that really came next)."""
    return -P[xs, ys].log().mean().item()


def sample(P, g, n=5):
    names = []
    for _ in range(n):
        out, ix = [], 0
        while True:
            ix = torch.multinomial(P[ix], num_samples=1, replacement=True, generator=g).item()
            if ix == 0:
                break
            out.append(itos[ix])
        names.append("".join(out))
    return names


if __name__ == "__main__":
    xs, ys = bigrams(words)
    N = count_table(xs, ys)
    print(f"{len(words)} names, {len(xs)} bigrams")
    print(f"NLL, uniform guess (1/27):  {nll(torch.full((27, 27), 1 / 27), xs, ys):.4f}")
    print(f"NLL, raw counts:            {nll(probs(N, smoothing=0), xs, ys):.4f}")
    print(f"NLL, counts + 1 smoothing:  {nll(probs(N), xs, ys):.4f}")
    print("samples:", sample(probs(N), torch.Generator().manual_seed(2147483647)))
