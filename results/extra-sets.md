# Scores on MNIST train and 240,000 other images

- **MNIST train:** the 60,000 training images. Most programs were fitted or tuned on these, so this column shows fit, not quality.
- **QMNIST-50k:** the 50,000 test digits of the original MNIST collection that were never released with it. New images.
- **Shifted:** the MNIST test images moved one pixel left, right, up and down (40,000).
- **MNIST-C:** the MNIST test images with 15 kinds of damage, such as fog and blur (150,000).

None of the last three was used to build or pick a program, with one exception: the highest-score networks were looked at on QMNIST-50k while they were put together.
† means picked by its MNIST test score. Shifted and MNIST-C are made from the MNIST test images, so they do not remove that luck. QMNIST-50k does.

"Run with" says what gave the answers. "File" is the program itself. A "copy" is a faster rewrite, checked against the program on training images. To run any of these with the program itself: `python check/score.py --set qmnist50k FILE` (or `train`, `shifted`, `mnist_c`).

The training column was run with the program itself for highest score, 99% and 0 and 1 byte. The other training scores come from the search logs and were mostly measured with faster copies, so they can be a few images off.

## Highest score

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| three.py + w (networks of a 2020 paper) | 2.0 MB | 99.99% | 99.83% | 99.62% | 99.81% | 67.96% | file, on the graphics chip |

## 99% and up

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| mnist349.jelly † | 349 | 98.87% | 99.01% | 98.48% | 99.01% | 70.95% | file |
| mnist376.jelly | 376 | 99.04% | 99.05% | 98.72% | 99.05% | 72.09% | file |
| mnist545.jelly † | 545 | 99.24% | 99.20% | 98.94% | 99.20% | 71.00% | file |
| mnist618.py.gz | 618 | 98.89% | 99.02% | 98.68% | 98.72% | 73.28% | file |

## Symbolic, no neural network

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| full/inkfit.py | 9,796 | 98.51% | 98.80% | 98.41% | 98.80% | 79.03% | same-answers C port |
| inkfit.py | 1,587 | 98.51% | 98.80% | 98.51% | 98.80% | 80.65% | C copy (same test score) |
| C inkfit.c | 1,329 | 98.52% | 98.53% | 98.43% | 98.53% | 77.32% | fast C version |
| Rust inkfit.rs | 2,085 | 98.44% | 98.70% | 98.42% | 98.66% | 78.08% | faster copy, 600 of 600 the same |
| APL inkfit609 | 609 | 98.94% | 98.97% | 98.73% | 98.95% | 78.10% | C copy, 10,000 of 10,000 the same |
| APL inkfit410 | 410 | 97.92% | 98.03% | 97.85% | 98.05% | 75.25% | file |
| APL inkfit320 | 320 | 97.09% | 97.54% | 97.30% | 97.50% | 74.81% | file |
| APL inkfit310 | 310 | 96.07% | 96.25% | 96.09% | 96.20% | 73.51% | file |
| full/S1.py | 5,972 | 98.10% | 98.45% | 98.09% | 98.45% | 74.19% | same-answers C port |
| S1.py | 1,212 | 97.78% | 97.48% | 97.53% | 97.47% | 75.87% | file |
| C S1.c | 1,041 | 98.11% | 98.32% | 98.08% | 98.32% | 78.39% | file |
| Rust s1.rs | 1,490 | 97.47% | 97.58% | 97.40% | 97.58% | 74.87% | faster copy, 600 of 600 the same |
| full/H1.py | 6,006 | 96.71% | 97.13% | 96.79% | 97.13% | 70.93% | same-answers C port |
| H1.py | 1,206 | 96.69% | 96.70% | 96.58% | 96.69% | 73.06% | file |
| C H1.c | 893 | 96.71% | 97.00% | 96.70% | 97.00% | 74.14% | file |
| Rust h1.rs | 1,420 | 96.71% | 96.86% | 96.74% | 96.85% | 73.31% | faster copy, 600 of 600 the same |
| full/H2.py | 756 | 95.22% | 95.42% | 95.19% | 95.43% | 74.16% | same-answers C port |
| H2.py | 752 | 95.23% | 95.37% | 95.15% | 95.38% | 74.23% | file |
| C H2.c | 860 | 95.32% | 95.35% | 95.28% | 95.35% | 69.92% | file |
| Rust h2.rs | 1,224 | 95.62% | 95.94% | 95.51% | 95.96% | 72.36% | faster copy, 600 of 600 the same |

## λM

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| lambda48.lm † | 48 | 96.15% | 96.84% | 96.22% | 96.84% | 70.51% | file |
| lambda48-first.lm † | 48 | 96.17% | 96.76% | 96.14% | 96.76% | 70.12% | file |
| lambda48-trainpick.lm | 48 | 96.21% | 96.45% | 96.12% | 96.45% | 71.62% | file |

## Scribble

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| digits15.scr † | 15 | 94.92% | 95.59% | 95.15% | 95.58% | 69.61% | file |

## Jelly

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| mnist77.jelly | 77 | 94.44% | 95.06% | 94.18% | 92.84% | 80.27% | original Jelly |
| mnist76.jelly † | 76 | 94.16% | 95.21% | 94.01% | 92.58% | 79.22% | original Jelly |
| mnist76-first.jelly † | 76 | 94.18% | 95.14% | 94.08% | 92.60% | 79.55% | exact NumPy copy |
| mnist78.jelly | 78 | 94.59% | 95.15% | 94.42% | 92.78% | 79.11% | exact NumPy copy |

## Probability

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| median85.jelly | 85 | 94.59% | 95.14% | 94.42% | 92.77% | 77.92% | exact NumPy copy |
| halving91.jelly | 91 | 94.59% | 95.15% | 94.42% | 92.77% | 79.00% | exact NumPy copy |

## Python

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| mnist142.py † | 142 | 94.31% | 95.10% | 94.13% | 92.13% | 72.51% | file |
| mnist141.py | 141 | 94.10% | 94.87% | 93.97% | 91.56% | 68.94% | file |
| S0ME2, 146 bytes, for comparison | 146 | n/a | 95.10% | 94.07% | 92.23% | 72.91% | file |

## Original tweet rules

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| mnist146.py | 146 | 94.16% | 94.64% | 94.04% | 91.71% | 66.74% | file |

## 0 and 1 byte

| Program | Bytes | MNIST train | MNIST test | QMNIST-50k | Shifted | MNIST-C | Run with |
|---|---|---|---|---|---|---|---|
| 0 bytes + 290-byte interpreter | 0 + 290 | 94.70% | 95.24% | 94.65% | 93.45% | 66.34% | interpreter code in a loop |
| 0 bytes + 293-byte interpreter | 0 + 293 | 94.78% | 95.07% | 94.59% | 93.18% | 67.28% | interpreter code in a loop |
| 1 byte + 293-byte interpreter | 1 + 293 | 94.81% | 95.00% | 94.65% | 93.23% | 66.52% | interpreter code in a loop |
| 1 byte + 294-byte interpreter | 1 + 294 | 94.80% | 95.27% | 94.61% | 93.53% | 66.51% | interpreter code in a loop |
