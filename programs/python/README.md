<sub>[mnistiny](../../README.md) / programs / **python**</sub>

# Python

A one-line classifier in `pylab`. The program gets the image as `X` and leaves the digit in `p`.

| File | Bytes | Test | Training |
|---|---:|---:|---:|
| mnist142.py | 142 | 9,510 = 95.10% | 94.32% |
| mnist141.py | 141 | 9,487 = 94.87%, **below 95%** | 94.10% |

Best before: 142 bytes, 95.10% (S0ME2, benchmark issue 18). **This is a tie, not a win.**

## Good to know

- `mnist142.py` is [S0ME2's program](https://github.com/S0ME2/MNIST_142) with four weights changed. It gives the same score. Three such variants were tested, and this is the best by test score. Their repository states no licence.
- `mnist141.py` has weights from random starts.
- The form (gradients, inverse FFT, sines of byte powers) goes back to Miles Cranmer, SolsticeEm73365, ajanraj and others. See [CREDITS.md](../../docs/CREDITS.md).

The search code is not here: it was adapted from [ajanraj/mnist](https://github.com/ajanraj/mnist) and [paul-tian/mnist-154](https://github.com/paul-tian/mnist-154), which are the better place to read it.

```bash
python check/score.py python/mnist142.py
```
