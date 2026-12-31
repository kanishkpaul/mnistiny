<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/banner-dark.png">
    <img src="docs/img/banner-light.png" alt="mnistiny: handwriting readers from 0 bytes to 2 MB, in ten categories" width="100%">
  </picture>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#check-every-score">Check every score</a> ·
  <a href="docs/REPRODUCE.md">Reproduce</a> ·
  <a href="docs/CREDITS.md">Credits</a> ·
  <a href="#cite">Cite</a>
</p>

In December 2026 [Miles Cranmer posted a program](https://x.com/MilesCranmer/status/2137236204248764563) that reads handwritten digits in 154 bytes, weights included. A lot of people started shaving bytes off it. This repo is my run at every version of that game I could find, plus a few I made up.

- **77 bytes** of Jelly get 95.06% of the MNIST test images right.
- **376 bytes** get 99.05%.
- **609 bytes** of APL get 98.97% with no neural network.

## A reader with no neural network

<p align="center"><img src="docs/img/inkfit.gif" alt="inkfit bends a pen drawing of every digit onto the ink and picks the one with the lowest cost" width="880"></p>

`inkfit` holds 39 pen drawings of the digits. It bends each one until it lies on the ink, and picks the one that fits with the least bending. The full version gets **98.80%**, with drawings typed in as points and never trained. You can see why it gave an answer: this drawing, bent this way. [How it works →](programs/symbolic)

## Results

Right answers on the 10,000 MNIST test images. "Best before" is the best public result I knew of on 31 December 2026.

### Ahead

| Category | Program | Size | Score | Best before |
|:--|:--|--:|--:|:--|
| **[Jelly](programs/jelly)** | [mnist77.jelly](programs/jelly/mnist77.jelly) | **77 B** | 95.06% | 78 B, 95.22% · morshalevz |
| | [mnist76.jelly](programs/jelly/mnist76.jelly) † | **76 B** | 95.21% | |
| **[99% and up](programs/ninety-nine)** | [mnist349.jelly](programs/ninety-nine/mnist349.jelly) † | **349 B** | 99.01% | 548 B, 99.16% · immanuelstarlinger |
| | [mnist376.jelly](programs/ninety-nine/mnist376.jelly) | **376 B** | 99.05% | |
| | [mnist545.jelly](programs/ninety-nine/mnist545.jelly) † | **545 B** | **99.20%** | |
| **[λM](programs/lambda-m)** | [lambda48.lm](programs/lambda-m/lambda48.lm) † | 48 B | **96.84%** | 48 B, 96.76% · bookworm1000-cyber |
| **[Scribble](programs/scribble)** | [digits15.scr](programs/scribble/digits15.scr) † | 15 B | **95.59%** | 15 B, 95.58% · Karaoki15 (one image) |

### Categories I made up

| Category | Program | Size | Score | What it is |
|:--|:--|--:|--:|:--|
| **[Symbolic](programs/symbolic)** | [inkfit609.sbcs](programs/symbolic/apl/inkfit609.sbcs) | 609 B | 98.97% | symbolic: drawings, no neural network |
| **[0 and 1 byte](programs/zero-byte)** | [an empty file](programs/zero-byte/empty) | 0 + 290 B | 95.24% | the 290-byte interpreter holds the weights |
| **[Probability](programs/probability)** | [median85.jelly](programs/probability/median85.jelly) | 85 B | 95.14% | decides by adding up probabilities |

### Tied or behind

| Category | Program | Size | Score | Best | |
|:--|:--|--:|--:|:--|:--|
| **[Python](programs/python)** | [mnist142.py](programs/python/mnist142.py) † | 142 B | 95.10% | 142 B, 95.10% · S0ME2 | tie |
| **[Original tweet rules](programs/tweet-rules)** | [mnist146.py](programs/tweet-rules/mnist146.py) | 146 B | 94.64% | 147 B, 95.31% · ajanraj | not beaten |
| **[Highest score](programs/highest-score)** | [three.py](programs/highest-score/three.py) and its weights | 2.0 MB | 99.83% | 99.91% · An et al. 2020 | not beaten |

> [!IMPORTANT]
> **† means picked by test score** from several finished files. Weights, strokes and settings were fitted on training images only, but picking the best of many adds some luck, so expect a little less on new digits. Each folder says how many files were tested, and the `test_log` files list the runs.

> [!NOTE]
> **Sizes count the program file only.** λM and Scribble have a digit reader built into the interpreter, so their bytes do not compare with Python's or Jelly's. A newer language, [Glyph](https://github.com/Sachin-2007/glyph-mnist), is at 13 bytes and 95.18%.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/size-vs-score-dark.png">
    <img src="docs/img/size-vs-score-light.png" alt="Program size against test score, this repo and others" width="860">
  </picture>
</p>

Scores on the training images and on 240,000 other images (QMNIST, shifted and damaged digits) are in [results/extra-sets.md](results/extra-sets.md).

## Check every score

```bash
git clone https://github.com/kanishkpaul/mnistiny && cd mnistiny
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt

python check/score.py jelly/mnist77.jelly     # one program
python check/score.py --all                   # all of them, compared with results/expected.json
```

The scorer runs the file on disk with its real interpreter or compiler. MNIST and the three original interpreters are downloaded the first time, at fixed versions. [REPRODUCE.md](docs/REPRODUCE.md) covers what each program needs and how to run the searches again.

## What is where

```text
programs/     the ten categories: programs, test logs, and how each one works
search/       code that found the weights and strokes for four of them
check/        the scorer, the data loader and the pinned interpreters
results/      expected scores, and scores on other image sets
docs/         rules, credits, licences and the reproduction guide
```

## Credits

Almost everything here stands on someone else's idea: Miles Cranmer, SolsticeEm73365, MancerAI, AngadBasandrai, morshalevz, immanuelstarlinger, Joe Philleo, bookworm1000-cyber, Karaoki15, csgbwk, S0ME2, ajanraj, and more. **[CREDITS.md](docs/CREDITS.md)** says who did what.

## Cite

Use the "Cite this repository" button on GitHub, or:

```bibtex
@software{paul2026mnistiny,
  author  = {Paul, Kanishk},
  title   = {mnistiny: tiny MNIST classifiers in ten categories},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/kanishkpaul/mnistiny}
}
```

## Licence

[MIT](LICENSE) for my own work. Parts that come from others keep their own terms, listed in [CREDITS.md](docs/CREDITS.md).
