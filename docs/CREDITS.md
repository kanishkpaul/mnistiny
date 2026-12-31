# Credits

Almost everything here stands on someone else's idea. What was used, and where:

| Who | What | Used in |
|---|---|---|
| [Miles Cranmer](https://x.com/MilesCranmer) | the 154-byte classifier that started it all, and its rules | everything, tweet-rules |
| [SolsticeEm73365](https://x.com/SolsticeEm73365) | gradient products, sine projection, weights from sin(byte^k) | jelly, ninety-nine, python, probability |
| [MancerAI](https://x.com/MancerAI_) | the 80-byte Jelly program | jelly, probability |
| [AngadBasandrai](https://github.com/AngadBasandrai) | the 78-byte form of that program | jelly, probability |
| [morshalevz](https://github.com/morshalevz) | one extra weight bit in the same bytes | jelly |
| [immanuelstarlinger](https://github.com/immanuelstarlinger) | [mnist-548](https://github.com/immanuelstarlinger/mnist-548), the layout of the 99% Jelly programs (MIT, [notice](licenses/mnist-548.txt)); the weights of [mnist-628](https://github.com/immanuelstarlinger/mnist-628) | ninety-nine |
| [Joe Philleo](https://github.com/jphilleo) | the PyTorch model behind mnist-628 (MIT, [notice](licenses/mnist-628.txt)) | mnist618.py.gz |
| [Gabfuwak / csgbwk](https://github.com/Gabfuwak/lambda-m) | the λM language | lambda-m |
| [bookworm1000-cyber](https://github.com/bookworm1000-cyber) | ranking candidates by a smooth safety margin | lambda-m |
| [Karaoki15](https://github.com/Karaoki15/scribble) | the Scribble language, and nine of the ten strokes in digits15.scr; comparing strokes by zone and direction | scribble, symbolic (H1, H2, S1) |
| [S0ME2](https://github.com/S0ME2) | the 142-byte program: mnist142.py is theirs with four weights changed | python |
| [ajanraj](https://github.com/ajanraj/mnist), [paul-tian](https://github.com/paul-tian/mnist-154), [fjqz177](https://github.com/fjqz177/mnist-golf-lab) | the block search, and published 147-byte programs used as starting points (MIT, [notice](licenses/ajanraj-mnist.txt)) | python, tweet-rules |
| [SanderGi](https://github.com/SanderGi/MNIST-Golf) | early Jelly and λM entries, read and compared | jelly, lambda-m |
| An, Lee, Park, Yang and So, [2020](https://arxiv.org/abs/2008.10400) | the three networks | highest-score |
| Revow, Williams and Hinton, [1996](https://doi.org/10.1109/34.506410) | reading digits by bending models of strokes | symbolic (inkfit) |
| [Dennis Mitchell](https://github.com/DennisMitchell/jellylanguage) | the Jelly language | jelly, ninety-nine, probability |
| [paperpaper886](https://github.com/paperpaper886/mnist-byte-golf-bench) | the benchmark, its rules and its extra tests | everything |

Data: [MNIST](https://huggingface.co/datasets/ylecun/mnist) (LeCun, Cortes, Burges), [QMNIST](https://github.com/facebookresearch/qmnist) (Yadav and Bottou), [MNIST-C](https://zenodo.org/records/3239543) (Mu and Gilmer).

Not included, only downloaded by scripts: the three interpreters, the data and the 2020 networks. λM's interpreter is under MIT + No Capture 1.1. Scribble, MnistSimpleCNN and S0ME2's repository state no licence.

If I missed you or got something wrong, please open an issue and I will fix it.
