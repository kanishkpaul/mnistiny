<sub>[mnistiny](../../README.md) / programs / **highest-score**</sub>

# Highest score

Accuracy first, size second. Three published networks vote, and their weights are cut to about 5 bits each.

| | Size | Test |
|---|---:|---:|
| three.py + w | 488 + 1,968,800 bytes | 9,983 = 99.83% |
| [An et al. 2020](https://arxiv.org/abs/2008.10400), best vote of nine networks | | 99.91% |

**Not beaten.** This is a compact version of their work.

- **The networks are not mine.** They come from [ansh941/MnistSimpleCNN](https://github.com/ansh941/MnistSimpleCNN): the first network each with 3x3, 5x5 and 7x7 filters. That repository states no licence, so the weights are not in this repo. `build.py` downloads them from there and makes the file `w`.
- Their authors kept each network at its best epoch on the test set, so the test set already had a say.
- The three files hold 18.2 MB as floats. On 50,000 QMNIST digits the vote makes 188 mistakes after packing and 190 before.
- I also looked at the networks on those QMNIST digits while putting this together.

```bash
python programs/highest-score/build.py              # makes the file w and checks it
python check/score.py highest-score/three.py
```
