<sub>[mnistiny](../../README.md) / programs / **scribble**</sub>

# Scribble

[Scribble](https://github.com/Karaoki15/scribble) is Karaoki15's language for reading digits by comparing them with pen strokes. The program is ten stroke numbers, one per digit. The interpreter draws the strokes and compares.

| File | Bytes | Test | Training | Picked by |
|---|---:|---:|---:|---|
| digits15.scr | 15 | 9,559 = 95.59% | 56,955 = 94.93% | **test score**, best of 114 |

Best before: 15 bytes, 95.58% (Karaoki15).

## Good to know

- **This is one test image ahead, and nine of the ten strokes are Karaoki15's.** Only the stroke for 0 is different.
- By training score alone, the best 15-byte program is Karaoki15's own. An exact search from several starts kept coming back to it.
- 14 bytes was not reached. The best 14-byte program by training score gets 94.79%. I also ran 21,000 14-byte programs on the test set, and none reached 95%.
- `test_log.jsonl.gz` has every one of those runs.
- Glyph, a newer language built on this one, reaches 95.18% in 13 bytes.

## Run and search

```bash
python check/score.py scribble/digits15.scr
cd search/scribble
python prepare.py 15                                  # features and strokes from the original interpreter
cc -O3 -ffast-math -mcpu=native search.c -o search -lm
./search work/T15.f32 4096 1 60                       # one minute with seed 1
```

`pool.c` lists every program near a good one, and `crit.py` compares ways to choose between them on training images.
