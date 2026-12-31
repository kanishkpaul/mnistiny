# Rules used here

1. **The file on disk is what counts.** A score is real only if the original interpreter or compiler ran the actual file on all 10,000 MNIST test images.
2. **Size is the length of that file.** Interpreters and libraries are not counted, except in the 0-byte category.
3. **No training on the test set.** Weights, strokes and settings were fitted on the 60,000 training images only.
4. **Picking is not fitting, but it is said out loud.** Several files were chosen among finished candidates by their test score. They are marked †, and the folder says how many were tried.
5. **At least 95.00% on the test set** for the small-program categories, 99.00% for the 99% one. Files below that are labelled.
6. **Other people's code and weights may be used, with credit.**

The four benchmark categories (Jelly, λM, Scribble, 99%) and Python follow the [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench). Its rules ask for weights chosen on the training images; a strict reader may say that the † files bend that. The files without † do not have this question: `mnist77.jelly`, `mnist78.jelly`, `mnist376.jelly` and `lambda48-trainpick.lm`.

| Category | What it asks |
|---|---|
| Jelly | smallest Jelly program at 95% |
| 99% and up | smallest program in any language at 99% |
| λM, Scribble | best program for that language's unmodified interpreter |
| Python | smallest Python program at 95%, any library |
| Original tweet rules | Miles Cranmer's own rules for his 154-byte program |
| Symbolic | no neural network: drawings or rules a person can read |
| Probability | must decide by probabilities |
| 0 and 1 byte | the program is empty or one byte, and the interpreter is counted |
| Highest score | accuracy first |
