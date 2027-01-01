import torch
from bigram_count import count_table, nll, probs, sample
from bigram_nn import table, train
from data import bigrams, words

if __name__ == "__main__":
    xs, ys = bigrams(words)
    N = count_table(xs, ys)
    W_reg = train(xs, ys, log_every=0)
    models = {
        "counts, no smoothing": probs(N, smoothing=0),
        "counts, +1 smoothing": probs(N),
        "net, no regularization": table(train(xs, ys, reg=0.0, log_every=0)),
        "net, regularization 0.01": table(W_reg),
    }
    for name, P in models.items():
        print(f"{name:26s} NLL {nll(P, xs, ys):.4f}")
    penalty = 0.01 * (W_reg**2).mean().item()
    print(f"net, regularization 0.01   NLL + penalty {nll(models['net, regularization 0.01'], xs, ys) + penalty:.4f}")

    P_count, P_net = models["counts, no smoothing"], models["net, no regularization"]
    diff = (P_net - P_count).abs()
    weight = N.float() / N.sum()
    print(f"\nnet table vs count table: biggest gap {diff.max():.4f}, "
          f"gap on a typical bigram {(diff * weight).sum():.5f}")
    for name in ("counts, +1 smoothing", "net, regularization 0.01"):
        print(f"{name:26s}", sample(models[name], torch.Generator().manual_seed(2147483647)))
