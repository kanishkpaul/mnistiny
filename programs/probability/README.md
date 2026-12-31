<sub>[mnistiny](../../README.md) / programs / **probability**</sub>

# Probability

My own category: programs that turn the ten scores into probabilities and decide from those. I know of no other entry, so these are first entries, not beaten records.

| File | Bytes | Test | How it decides |
|---|---:|---:|---|
| median85.jelly | 85 | 9,514 = 95.14% | Adds up the ten probabilities in order. The digit is where the running total passes one half |
| halving91.jelly | 91 | 9,515 = 95.15% | Keeps whichever half of the digits has more probability, and repeats until one is left |

## What I learned

- The probability step adds bytes, not accuracy. Taking the largest of the ten scores gives almost the same answers in 78 bytes.
- Halving works as a way to use the evidence but not to collect it. With separate weights for each question ("is it 0 to 4?", then half again), the best program got 91.10%. The first question is the hardest: 0, 1, 2, 3 and 4 have nothing in common as shapes.

## Good to know

- The probabilities are far too confident: 99.4% on average for the top digit, when about 95% of answers are right.
- The front half is the 78-byte Jelly program in [jelly](../jelly), with the same credits. Its weights were picked by training score, but their test score was already known.
- 14 full test runs, all in `test_log.jsonl`.

```bash
python check/score.py probability/median85.jelly
```
