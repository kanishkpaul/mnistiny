<sub>[mnistiny](../../README.md) / programs / **lambda-m**</sub>

# λM

[λM](https://github.com/Gabfuwak/lambda-m) is a lambda calculus with one extra command for reading digits. A program is `M` and 47 weight bytes. The interpreter does the rest: it straightens the digit, measures edge directions and adds up scores.

| File | Bytes | Test | Training | Picked by |
|---|---:|---:|---:|---|
| lambda48.lm | 48 | 9,684 = 96.84% | 57,689 | **test score**, best of one batch of 100 |
| lambda48-trainpick.lm | 48 | 9,645 = 96.45% | 57,726 | training score |
| lambda48-first.lm | 48 | 9,676 = 96.76% | 57,701 | **test score**, first round |

Best before: 48 bytes, 96.76% (bookworm1000-cyber), rerun here.

48 bytes is the floor. `M` is the only command that looks at the image and it needs exactly 47 bytes after it.

## Good to know

- The digit reader is part of the language. Do not compare 48 bytes here with 48 bytes of Jelly or Python.
- The batch of 100 was chosen and frozen before any of it was tested. It averages 96.48%, so part of the 96.84% is luck. 109 different files of mine were tested in all.
- bookworm1000-cyber's file does better on two other image sets: QMNIST (96.26% against 96.22%) and MNIST-C (73.57% against 70.51%).
- Weights are my own, from random starts. Ranking the batch by a smooth safety margin is bookworm1000-cyber's idea.

## Run and search

```bash
python check/score.py lambda-m/lambda48.lm
python check/interpreters.py
cd search/lambda-m
cc -O3 -std=c11 -ffp-contract=off -shared -fPIC -o feat.so feat.c -lm   # the interpreter's own feature code
python pool.py 1 600                                                     # 10 minutes with seed 1
```

The interpreter has its own licence (MIT + No Capture 1.1). It is downloaded, not included.
