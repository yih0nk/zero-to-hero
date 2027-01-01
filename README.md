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

## makemore

A character-level bigram model of names, built two ways, following [building makemore](https://www.youtube.com/watch?v=PaCmpygFfXo). `names.txt` is from his [karpathy/makemore](https://github.com/karpathy/makemore) (MIT License).

- `data.py`: reads the names and turns them into (this character, next character) pairs
- `bigram_count.py`: counts the pairs into a 27×27 table, turns each row into probabilities, samples names
- `bigram_nn.py`: the same model as one 27×27 weight matrix trained by gradient descent
- `compare.py`: runs both and prints their losses side by side
- `test_bigram.py`: checks the probability rows, the `keepdim` bug and the one-hot row lookup (not from the video)

Loss is the average negative log likelihood over all 228,146 bigrams. Guessing uniformly gives 3.2958.

| Model | Loss |
|---|---|
| Counts, no smoothing | 2.4540 |
| Counts, +1 smoothing | 2.4546 |
| Net, no regularization, 1,000 steps | 2.4554 |
| Net, regularization 0.01, 1,000 steps | 2.4604 |

The video prints the net's loss with the regularization penalty added in. Counted that way the last row is 2.4804, and it passes his notebook's 2.4818 between steps 200 and 1,000.

```bash
python3 makemore/compare.py
python3 -m pytest makemore/test_bigram.py
```
