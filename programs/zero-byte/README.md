<sub>[mnistiny](../../README.md) / programs / **zero-byte**</sub>

# 0 and 1 byte

An empty file that classifies MNIST. The trick is in plain sight: **the interpreter holds the weights**. That is the point of the category. If the interpreter is not counted, program size can go all the way to zero, so here it is counted.

| Program | Interpreter | Total | Test |
|---|---|---:|---:|
| `empty`, 0 bytes | interp290.c | 290 | 9,524 = 95.24% |
| `empty`, 0 bytes | interp293.c | 293 | 9,507 = 95.07% |
| `one-for-293.bin`, 1 byte | interp293-for-1-byte.c | 294 | 9,500 = 95.00% |
| `one-for-294.bin`, 1 byte | interp294-for-1-byte.c | 295 | 9,527 = 95.27% |

I know of no other entry in this category.

## The language

A program is up to 8 bytes. Each byte replaces one of the interpreter's 55 or so built-in feature weights, and an empty program keeps the defaults. There is no special case for an empty file. Other programs give other answers.

## Good to know

- Weights were fitted on training images. interp293 had the best training score; interp290 was chosen for its size after its test score had been seen.
- 95.00% for the 1-byte program is exactly on the line.
- `test_log.jsonl` has the runs. The fitting code is not in this repo.

```bash
python check/score.py zero-byte/interp290.c
```

By hand: `cc -Ofast -w -std=gnu89 interp290.c -o interp290`, then image as 784 raw bytes on stdin and the program on file handle 3: `./interp290 < image.raw 3< empty`. Give the image as a file. Through a pipe it can arrive in two parts, and the program reads only the first.
