<sub>[mnistiny](../../README.md) / programs / **tweet-rules**</sub>

# Original tweet rules

Miles Cranmer's own rules for his 154-byte program, [as he listed them](https://x.com/MilesCranmer/status/2137489204334506114): plain NumPy and printable characters among them.

| File | Bytes | Test | Training |
|---|---:|---:|---:|
| mnist146.py | 146 | 9,464 = 94.64%, **below 95%** | 56,494 = 94.16% |

Best: 147 bytes, 95.31% (ajanraj). **Not beaten.** This file is a byte shorter but misses 95%.

- Picked by training score. Two of my files were tested.
- The search also started from published 147-byte programs, ajanraj's among them, so the weights are not from scratch.
- 146 bytes with 49 printable weights looks close to its limit. Scores at this size stopped near 94.2% on training images, and about 94.4% would be needed.
- The search was adapted from ajanraj/mnist and is not included, see the [python](../python) folder.

```bash
python check/score.py tweet-rules/mnist146.py
```
