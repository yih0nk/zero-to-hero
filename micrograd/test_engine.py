import random

import torch
from engine import Value
from nn import MLP
from train import XS, YS, loss_fn

TOL = 1e-6


def leaf(x):
    return torch.tensor(x, dtype=torch.float64, requires_grad=True)


def max_diff(name, ours, theirs):
    assert len(ours) == len(theirs)
    diff = max(abs(a - b) for a, b in zip(ours, theirs))
    print(f"\n{name}: {len(ours)} numbers compared, max diff {diff:.3e}")
    return diff


def compare(name, f, inputs):
    ours = [Value(x) for x in inputs]
    theirs = [leaf(x) for x in inputs]
    out, out_t = f(*ours), f(*theirs)
    out.backward()
    out_t.backward()
    return max_diff(
        name,
        [out.data] + [v.grad for v in ours],
        [out_t.item()] + [t.grad.item() for t in theirs],
    )


def test_every_op_with_reuse():
    def f(a, b, c):
        d = a * b + c
        e = (d - a) / b + 2 / c - (1 - d) * 3
        return (e * 0.1).tanh() + (a / 10).exp() * d**2 + d * e

    assert compare("every op", f, [2.0, -3.0, 10.0]) < TOL


def test_tanh_neuron():
    def f(x1, x2, w1, w2, b):
        return (x1 * w1 + x2 * w2 + b).tanh()

    assert compare("tanh neuron", f, [2.0, 0.0, -3.0, 1.0, 6.8813735870195432]) < TOL


def test_mlp_loss():
    random.seed(1337)
    model = MLP(3, [4, 4, 1])
    loss = loss_fn(model)
    loss.backward()

    out = torch.tensor(XS, dtype=torch.float64)
    layers = []
    for layer in model.layers:
        W = leaf([[w.data for w in n.w] for n in layer.neurons])
        b = leaf([n.b.data for n in layer.neurons])
        layers.append((W, b))
        out = torch.tanh(out @ W.T + b)
    loss_t = ((out.squeeze() - torch.tensor(YS, dtype=torch.float64)) ** 2).sum()
    loss_t.backward()

    theirs = [loss_t.item()]
    for W, b in layers:
        for w_grad, b_grad in zip(W.grad, b.grad):
            theirs += w_grad.tolist() + [b_grad.item()]
    ours = [loss.data] + [p.grad for p in model.parameters()]
    assert max_diff("MLP loss", ours, theirs) < TOL
