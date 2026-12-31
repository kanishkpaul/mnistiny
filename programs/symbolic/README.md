<sub>[mnistiny](../../README.md) / programs / **symbolic**</sub>

# Symbolic: no neural network

These programs hold pen drawings of the digits and compare them with the image. There are no trained network weights and no stored training images.

![Drawings](../../docs/img/drawings.png)

## Programs

| | Python, full | Python, short | C | Rust | APL |
|---|---:|---:|---:|---:|---:|
| **inkfit** | 9,796 B<br>98.80% | 1,587 B<br>98.80% | 1,329 B<br>98.53% | 2,085 B<br>98.70% | **609 B, 98.97%**<br>410 B, 98.03%<br>320 B, 97.54%<br>310 B, 96.25% |
| **S1** | 5,972 B<br>98.45% | 1,212 B<br>97.48% | 1,041 B<br>98.32% | 1,490 B<br>97.58% | |
| **H1** | 6,006 B<br>97.13% | 1,206 B<br>96.70% | 893 B<br>97.00% | 1,420 B<br>96.86% | |
| **H2** | 756 B<br>95.42% | 752 B<br>95.37% | 860 B<br>95.35% | 1,224 B<br>95.94% | |

MNIST test set. `full/` holds the readable versions, with C ports that give exactly the same answers as the Python on all 70,000 MNIST images. The short versions cut parts of the method and give slightly different answers.

## How they work

**inkfit** redraws the image. Each drawing is leaned and stretched to match the ink, then bent in 12 rounds until it lies on the ink. Shifting, leaning and resizing are cheap, bending costs more. The bent drawing is drawn again with the image's own pen width. The digit whose drawing explains the ink best with the least bending wins.

**H1, H2, S1** make 50 to 100 shaky copies of each drawing, measure stroke directions zone by zone, and let the most similar copies vote.

## Where the drawings came from

- **Full-length inkfit and H1:** the drawings and settings were typed as lists of points. No program proposed or chose a value, so there was no training. They were picked by looking at training images, labels and accuracy, so they are not free of data.
- **S1:** the drawings of H1, then moved by a search on training images.
- **The short versions and the APL programs:** drawings and constants were tuned by searches on training images. "No neural network" is true for them, "no training" is not.
- No test image was used to choose anything here. The logs are `test_log*.jsonl`; the file names in them are those of my working folder.

The bending idea follows [Revow, Williams and Hinton (1996)](https://doi.org/10.1109/34.506410), who trained their models. The measurements in H1, H2 and S1 are gradient histograms, and removing the slant and measuring zones follow Karaoki15's [Scribble](https://github.com/Karaoki15/scribble).

## Compared with others

- [tangine/mnist](https://github.com/tangine/mnist) reports 99.42% with written rules: more accurate than anything here. It uses about 14 MB of rules chosen from statistics on the training images, and its answers depend on the batch an image is in. inkfit reads each image alone.
- [Lulzx/mnist-wsp](https://github.com/Lulzx/mnist-wsp) reports 97.07%, with weights built from typed shapes.

I have not rerun either one.

## Where inkfit fails

A gap of two or three pixels often decides the digit: a 5 whose belly nearly closes reads as 6, an open 9 reads as 4. The right digit is second in 73% of its mistakes on training images.

## Run

```bash
python check/score.py symbolic/python/inkfit.py
python check/score.py symbolic/full/inkfit.c      # much faster
DYALOG=/path/to/dyalog/folder python check/score.py symbolic/apl/inkfit609.sbcs
```

The APL programs need [Dyalog APL](https://www.dyalog.com) 21. `.sbcs` is the counted file, one byte per symbol; `.apl` is the same text in UTF-8.
