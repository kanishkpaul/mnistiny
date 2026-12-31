<sub>[mnistiny](../../README.md) / programs / **jelly**</sub>

# Jelly, 95% and up

[Jelly](https://github.com/DennisMitchell/jellylanguage) is a code-golf language where most commands are one byte. The whole classifier, weights included, is in the file.

| File | Bytes | Test | Training | Picked by |
|---|---:|---:|---:|---|
| mnist77.jelly | 77 | 9,506 = 95.06% | 56,664 = 94.44% | training score |
| mnist76.jelly | 76 | 9,521 = 95.21% | 56,497 = 94.16% | **test score** |
| mnist76-first.jelly | 76 | 9,514 = 95.14% | 56,509 = 94.18% | **test score** |
| mnist78.jelly | 78 | 9,515 = 95.15% | 56,756 = 94.59% | training score, out of 12 |

Best before: 78 bytes, 95.22% (morshalevz).

## How it works

1. Blur the image by adding neighbouring rows and columns, nine times.
2. Take the square root, then the brightness change across and down as one complex number, and square it. Squaring makes both sides of a stroke agree.
3. Compare the result with a few sine waves in each direction. That gives about 30 numbers.
4. Multiply by one-bit weights, one row per digit. The largest sum wins.

The weights are one large base-250 number in the program text. Nine blur passes instead of seven, and one more weight bit in the same bytes, are what made 77 and 76 work.

## Good to know

- The 76-byte files are the best of 99 different 76-byte files run on the test set. Seven of the 99 reached 95%. Picked by training score alone, 76 bytes gets 94.77%.
- mnist77.jelly had the highest training score of 209 different 77-byte files that were tested. The training-score rule was applied after those test scores were known.
- 75 bytes: 244 files tested, best 94.90%.
- Weights are my own. The program structure is MancerAI's 80-byte design as shortened by AngadBasandrai. The extra weight bit follows morshalevz. The gradient and sine idea goes back to SolsticeEm73365.
- Byte 127 is avoided, because the benchmark reads it as a line break.
- `test_log.jsonl.gz` has all 648 test runs, including early ones scored with a mistake.

## Run and search

```bash
python check/score.py jelly/mnist77.jelly
cd search/jelly && mkdir -p out
python many.py 300 1 77                            # 5 minutes of fresh starts at 77 bytes
python lns.py 300 1 77 16 out/many77p7_5_1_0.json  # repair the best ones
```
