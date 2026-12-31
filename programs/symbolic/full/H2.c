/* Reads handwritten digits by comparing them with pen drawings. C port of H2.py: same drawings, settings and method.
   There are no trained network weights. The 30 drawings and the settings were typed as text and picked by
   looking at training images and training accuracy.

   in:  raw 28x28 uint8 images on standard input, 784 bytes each, no header, until the end
   out: one digit per line
   build: cc -std=c11 -O3 -o H2 H2.c -lm
   H2 -c   prints the likeness to all 1500 copies instead of the digit; H2 -f prints the 200 measured numbers (for checking)

   At the start every drawing is drawn 50 times with its points moved about. The same 200 numbers are measured in each copy and in the image.
   The 7 most alike copies vote. */
#include <math.h>
#include <stdio.h>
#include <string.h>

enum { DRAWINGS = 30, COPIES = 50, ALL = DRAWINGS * COPIES, VOTES = 7, FEATURES = 200 };

/* 8 points a drawing, joined by straight lines. Point s lies at x = 4 + 2 * (last digit of s), y = s / 5. Row r draws the digit r % 10. */
static const unsigned char DRAW[DRAWINGS][8] = {
    { 35,  52,  81, 113, 106,  78,  47,  35},   /* 0 */
    { 33,  33,  33,  33,  33,  33,  33, 125},   /* 1 */
    { 51,  34,  47,  86, 121, 101, 104, 118},   /* 2 */
    { 31,  31,  38,  74,  98, 126, 122, 110},   /* 3 */
    { 36,  36,  36,  80,  89,  86,  36, 125},   /* 4 */
    { 38,  38,  32,  71,  76, 108, 126, 110},   /* 5 */
    { 31,  31,  90, 122, 116,  88,  84, 101},   /* 6 */
    { 30,  30,  39,  86,  83,  88,  86, 124},   /* 7 */
    { 37,  33,  51,  73, 108, 125, 101,  48},   /* 8 */
    { 58,  58,  58,  35,  61,  84,  58, 127},   /* 9 */
    { 35,  52,  81, 113, 106,  78,  47,  35},   /* 0 */
    { 35,  35,  35,  35,  35,  35,  35, 125},   /* 1 */
    { 32,  35,  57,  86, 114, 100, 104, 109},   /* 2 */
    { 51,  34,  57,  73,  76, 108, 125, 101},   /* 3 */
    { 31,  31,  31,  61,  72,  77,  37, 127},   /* 4 */
    { 38,  38,  33,  82,  86, 117, 124, 101},   /* 5 */
    { 32,  32,  91, 123, 117,  98,  85, 101},   /* 6 */
    { 61,  61,  61,  61,  61,  31,  38, 124},   /* 7 */
    { 47,  34,  51, 107, 125, 102,  58,  47},   /* 8 */
    { 48,  48,  34,  51,  73,  77,  48, 127},   /* 9 */
    { 37,  33,  71, 112, 115,  98,  58,  36},   /* 0 */
    { 33,  33,  33,  33,  33,  33,  33, 125},   /* 1 */
    { 51,  51,  51,  34,  47,  76, 120, 127},   /* 2 */
    { 31,  34,  56,  73,  85, 107, 115, 121},   /* 3 */
    { 33,  33,  33,  33,  71,  77,  37, 126},   /* 4 */
    { 39,  32,  71,  74,  97, 116, 122, 110},   /* 5 */
    { 38,  38,  34,  81, 125, 108,  86,  92},   /* 6 */
    { 31,  31,  31,  31,  31,  31,  36, 125},   /* 7 */
    { 38,  33,  51, 107, 123, 101,  74,  48},   /* 8 */
    { 36,  33,  52,  73,  65,  36,  66, 124},   /* 9 */
};

/* Measures 8 stroke edge directions in 5x5 zones, after taking out position, size and slant. */
static void measure(const double *in, double *f) {
    double I[28][28], sum = 0, mx = 0, my = 0, V = 0, s = 0, U = 0, total = 0;
    for (int i = 0; i < 784; i++) sum += in[i];
    for (int i = 0; i < 784; i++) I[i/28][i%28] = in[i] / sum, mx += I[i/28][i%28] * (i % 28), my += I[i/28][i%28] * (i / 28);
    for (int y = 0; y < 28; y++) for (int x = 0; x < 28; x++) V += I[y][x] * (y - my) * (y - my);
    V = sqrt(V);                                                                    /* height of the ink */
    for (int y = 0; y < 28; y++) for (int x = 0; x < 28; x++) s += I[y][x] * (x - mx) * (y - my) / V;     /* slant */
    for (int y = 0; y < 28; y++) for (int x = 0; x < 28; x++) { double h = x - mx - s * (y - my) / V; U += I[y][x] * h * h; }
    U = sqrt(U + V * V / 5);                                                        /* width, not less than a share of the height */
    memset(f, 0, FEATURES * sizeof *f);
    for (int y = 0; y < 28; y++)
        for (int x = 0; x < 28; x++) {
            int l = x ? x - 1 : 0, r = x < 27 ? x + 1 : 27, u = y ? y - 1 : 0, d = y < 27 ? y + 1 : 27;
            double dx = (I[y][r] - I[y][l]) / (r - l), dy = (I[d][x] - I[u][x]) / (d - u);
            double zx = dx * U, zy = dx * s + dy * V, z = hypot(zx, zy);            /* edge direction as it would be without slant */
            if (!(z > 0)) continue;
            double v = (y - my) / V, h = (x - mx - s * v) / U;
            for (int q = 0; q < FEATURES; q++) {                                    /* q%8 is the direction, q%5 the column, q/40 the row */
                double turn = q % 8 * 0.7853981633974483, along = zx * cos(turn) - zy * sin(turn) - .7 * z;
                double a = 1.25 * h + 2 - q % 5, b = 1.25 * v + 2 - q / 40;
                if (along > 0) f[q] += along * exp2(-2 * (a * a + b * b));
            }
        }
    for (int q = 0; q < FEATURES; q++) total += f[q];
    for (int q = 0; q < FEATURES; q++) f[q] = sqrt(f[q] / total);
}

static double copy[FEATURES][ALL];

/* Draws and measures all copies. In copy t, point s is moved 2 pixels in direction t*s radians.
   Many pixels then lie exactly 2 pixels from a dot, and rounding in the last bit decides whether they get ink. So the position of a dot and
   its distance are worked out in the same steps as NumPy does on this Mac (fma, and sqrt(1 + (small/big)^2) * big in place of hypot). */
static void prepare(void) {
#pragma STDC FP_CONTRACT OFF     /* round after every step, except where fma says otherwise */
    for (int k = 0; k < ALL; k++) {
        const unsigned char *s = DRAW[k % DRAWINGS];
        double ink[784], px[8], py[8], f[FEATURES], t = k / DRAWINGS;
        for (int j = 0; j < 8; j++) px[j] = s[j] % 10 * 2 + 4 + 2 * cos(t * s[j]), py[j] = s[j] * .2 + 2 * sin(t * s[j]);
        for (int i = 0; i < 784; i++) {
            ink[i] = 0;
            for (int n = 0; n < 70; n++) {                                          /* 10 dots on every line; ink within 2 pixels of a dot */
                double u = n * .1;
                int j = u;
                double x = fabs(fma(px[j+1] - px[j], u - j, px[j]) - i % 28);
                double y = fabs(fma(py[j+1] - py[j], u - j, py[j]) - i / 28);
                double big = fmax(x, y), small = fmin(x, y) / big;
                if (sqrt(fma(small, small, 1)) * big < 2) ink[i] = 1;
            }
        }
        measure(ink, f);
        for (int q = 0; q < FEATURES; q++) copy[q][k] = f[q];
    }
}

int main(int argc, char **argv) {
    unsigned char in[784];
    int show = argc > 1 ? argv[1][1] : 0;
    prepare();
    while (fread(in, 1, 784, stdin) == 784) {       /* fread waits for the whole image, even if a pipe delivers it in pieces */
        double ink[784], f[FEATURES], like[ALL] = {0};
        int votes[10] = {0}, digit = 0;
        for (int i = 0; i < 784; i++) ink[i] = in[i];
        measure(ink, f);
        for (int q = 0; q < FEATURES; q++) for (int k = 0; k < ALL; k++) like[k] += f[q] * copy[q][k];
        if (show == 'f') for (int q = 0; q < FEATURES; q++) printf("%.17g%c", f[q], q < FEATURES - 1 ? ' ' : '\n');
        if (show == 'c') for (int k = 0; k < ALL; k++) printf("%.17g%c", like[k], k < ALL - 1 ? ' ' : '\n');
        if (show) continue;
        for (int n = 0; n < VOTES; n++) {
            int best = 0;
            for (int k = 0; k < ALL; k++) if (like[k] > like[best]) best = k;
            votes[best % 10]++; like[best] = -1;
        }
        for (int d = 0; d < 10; d++) if (votes[d] > votes[digit]) digit = d;        /* the smaller digit wins a tied vote */
        printf("%d\n", digit);
    }
    return 0;
}
