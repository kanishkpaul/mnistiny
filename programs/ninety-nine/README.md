<sub>[mnistiny](../../README.md) / programs / **ninety-nine**</sub>

# 99% and up

| File | Bytes | Test | Training | Picked by |
|---|---:|---:|---:|---|
| mnist376.jelly | 376 | 9,905 = 99.05% | 99.04% | training score, best of the 12 tested at this size |
| mnist349.jelly | 349 | 9,901 = 99.01% | 98.87% | **test score**, best of 55 |
| mnist545.jelly | 545 | 9,920 = 99.20% | 99.24% | **test score** |
| mnist618.py.gz | 618 | 9,902 = 99.02% | 98.89% | same weights as an existing program |

Best before: 548 bytes, 99.16% by its author's report (immanuelstarlinger, Jelly). I have not rerun it.

## How the Jelly files work

1. Straighten the slant, then measure the centre and spread of the ink.
2. Brightness change across and down, their products, and the squared ink: four maps.
3. Compare each map with sine waves placed on the digit's own centre. That gives 100 numbers.
4. One hidden layer of squared units, then ten outputs. Each weight byte `b` stands for ten weights, sin(b), sin(b²), up to sin(b¹⁰).

This is immanuelstarlinger's [mnist-548](https://github.com/immanuelstarlinger/mnist-548) layout (MIT). What is new:

- rows of weights can have different lengths, each its own string
- the output layer reuses the start of the first row, so it costs no bytes
- a shorter sum (`+Ɲ`)
- my own weights, searched from random starts

`mnist545.jelly` keeps their weight layout.

`mnist618.py.gz` is Joe Philleo's PyTorch model with the weights of [mnist-628](https://github.com/immanuelstarlinger/mnist-628) (MIT). Only the code and packing are mine.

## Good to know

- Weights were fitted on the 60,000 training images and distorted copies of them, never on test images. `test_log.jsonl` has 452 valid test runs, plus 68 marked invalid that were decoded wrongly by mistake.
- **mnist376** had the best training score of its size. But the size itself is one of 18 that were tested, and at most other sizes the file with the best training score stayed a little under 99%.
- **mnist349** is over the line by one image and is the only one of 55 that is. It is the smallest I have, and it is partly luck: its training score is lower than its test score.
- On average these files score 0.07 points lower on the test images than on the training images.
- On 50,000 new digits (QMNIST) all four are under 99%: mnist545 gets 98.94%, mnist376 98.72%, mnist618 98.68% and mnist349 98.48%.
- One design choice, the longer image preparation, was also made on test scores.

## Run and search

```bash
python check/score.py ninety-nine/mnist376.jelly
cd search/ninety-nine
python features.py 13                 # features of the training images and 12 distorted copies
python scan.py "[(5,(100,90,90),dict(R=16,lr=.2,wd=.05,wd1=.01,cl=2,steps=20000,B=1536,seed=1))]" 13 OLD
python write.py pool.jsonl out.jelly  # the best by training score, as a Jelly file
```

`(100,90,90)` are the row lengths, and `OLD` names the image preparation used in these files. The final weights came from longer runs of this search, on this Mac and on Kaggle T4 GPUs, up to about 40 minutes each.
