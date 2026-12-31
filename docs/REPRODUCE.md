# Reproducing the results

There are three levels. The first is exact, the third is not.

## 1. Check the scores

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python check/score.py --all
```

This runs each file on the 10,000 MNIST test images and prints `same` or `DIFFERENT` against `results/expected.json`. Useful options:

| Command | |
|---|---|
| `python check/score.py FILE ...` | only these files |
| `--skip python/inkfit,rust` | leave out paths containing these words |
| `--first 500` | a quick look at the first 500 images |
| `--set train` | the 60,000 training images; also `qmnist50k`, `shifted`, `mnist_c` |
| `--save out.json` | write the counts to a file |

What it needs:

| For | Needs |
|---|---|
| everything | Python 3.12, git, a C compiler, about 200 MB of disk |
| `programs/symbolic/rust` | `rustc` (1.99 was used) |
| `programs/symbolic/apl` | Dyalog APL 21, with `DYALOG` set to the folder that holds its `dyalog` program; skipped otherwise |
| `programs/highest-score` | run `python programs/highest-score/build.py` first; skipped otherwise |
| `--set mnist_c` | a 247 MB download |

The Jelly, λM and Scribble programs take seconds to a few minutes. The short symbolic programs are the slow ones: some take several minutes each, because they rebuild their drawings every time they start. `--skip symbolic/python,symbolic/c/,symbolic/rust` leaves those out.

### What is pinned

- **Interpreters**, at exact commits, unchanged (`check/interpreters.py`): Jelly `70c9fd9`, λM `bb0a6a6`, Scribble `bea8ebf`.
- **Data**, by SHA-256 (`check/data.py`).
- **Python packages**, in `requirements.txt`.
- **The programs**, in `SHA256SUMS`: `shasum -a 256 -c SHA256SUMS`.

### Where it was checked

The scores in `results/expected.json` were measured on an Apple silicon Mac (macOS 27, Apple clang 21). I have not tried Linux or Windows. Small differences are possible there:

- The C programs use `-Ofast`, and that lets each compiler round differently.
- Scribble's interpreter leaves the order of two random calls to the compiler, so another compiler may draw slightly different strokes. The lead there is one image, so it could disappear.
- The Python programs follow NumPy's sine and power functions, which can differ between machines.

If you get other numbers, please open an issue with your compiler and system.

## 2. Rebuild a file from its parts

- `python programs/highest-score/build.py` makes the 2.0 MB weights file from the published networks, and checks that the contents are the ones that were scored.
- `search/jelly/build.py` and `search/ninety-nine/mk.py` turn weights into Jelly files.

## 3. Search again

```bash
pip install -r search/requirements.txt
```

| Folder | What it does | Time for a first result |
|---|---|---|
| `search/jelly` | one-bit weights for 75 to 78 bytes | 5 minutes |
| `search/ninety-nine` | weight bytes for the 99% layout | 5 to 40 minutes |
| `search/lambda-m` | 47 weight bytes | 10 minutes |
| `search/scribble` | exact search for ten strokes (plain C) | 1 minute |

The README of each category in `programs/` has the commands. The first three need `mlx`, so a Mac with Apple silicon. Seeds are fixed by argument, but these searches also stop by the clock, so a second run will not give the same bytes. Expect similar training scores. The published files are the best of many runs.

**Not included:** the searches for `python`, `tweet-rules`, `probability`, `zero-byte` and the short symbolic programs. They were one-off scripts, and those for Python were adapted from other people's repositories. For those categories you can check the files but not remake them from here.

## Test set use

Every kept test run is in the `test_log` files, one JSON object per line. Files picked by test score are marked † in the README, and [RULES.md](RULES.md) says what that means.
