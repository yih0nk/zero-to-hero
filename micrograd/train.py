import random

from nn import MLP

XS = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
YS = [1.0, -1.0, -1.0, 1.0]


def loss_fn(model):
    return sum((model(x) - y) ** 2 for x, y in zip(XS, YS))


def train(model, steps=100, lr=0.05):
    for step in range(steps):
        loss = loss_fn(model)
        for p in model.parameters():
            p.grad = 0.0
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        if step % 10 == 0:
            print(f"step {step:3d}  loss {loss.data:.6f}")
    return loss_fn(model).data


if __name__ == "__main__":
    random.seed(1337)
    model = MLP(3, [4, 4, 1])
    print("parameters:", len(model.parameters()))
    print(f"final loss: {train(model):.6f}")
    print("predictions:", [round(model(x).data, 3) for x in XS], "targets:", YS)
