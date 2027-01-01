import torch
import torch.nn.functional as F
from bigram_count import count_table, nll, probs
from data import bigrams, words

xs, ys = bigrams(words)
N = count_table(xs, ys)


def test_rows_sum_to_one():
    assert torch.allclose(probs(N).sum(1), torch.ones(27))


def test_dropping_keepdim_divides_by_the_wrong_totals():
    P = (N + 1).float()
    bad = P / P.sum(1)
    assert torch.equal(bad, P / P.sum(1).view(1, 27))
    assert not torch.allclose(bad.sum(1), torch.ones(27))


def test_one_hot_times_W_picks_a_row():
    W = torch.randn((27, 27), generator=torch.Generator().manual_seed(0))
    assert torch.equal(F.one_hot(xs[:100], num_classes=27).float() @ W, W[xs[:100]])


def test_count_model_beats_uniform():
    uniform = nll(torch.full((27, 27), 1 / 27), xs, ys)
    assert abs(uniform - torch.log(torch.tensor(27.0)).item()) < 1e-4
    assert abs(nll(probs(N), xs, ys) - 2.4546) < 1e-3
