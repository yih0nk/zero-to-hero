# zero-to-hero

Working through Andrej Karpathy's [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series. The designs are his, and the code here follows his videos closely. This repo is for learning, not original work.

## micrograd

A tiny autograd engine and neural network, following [building micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) and his [karpathy/micrograd](https://github.com/karpathy/micrograd) (MIT License).

- `engine.py`: `Value`, a number that remembers how it was made, so gradients can flow back through it
- `nn.py`: `Neuron`, `Layer` and `MLP`, built from `Value`
- `train.py`: gradient descent on a 4-example dataset
- `test_engine.py`: checks gradients against PyTorch (not from the video)

| Check | Result |
|---|---|
| Max gradient difference from PyTorch | about 1e-14 (test limit: 1e-6) |
| MLP loss after 100 steps | 0.005 (from 6.005) |

Needs Python 3.10+, plus `torch` and `pytest` for the test.

```bash
python3 micrograd/train.py
python3 -m pytest -s micrograd/test_engine.py
```
