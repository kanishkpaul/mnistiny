/* Reads handwritten digits by comparing them with pen drawings redrawn by a shaky hand. C port of H1.py, and with -DS1 of
   S1.py, which is the same method with other points and NEAREST 20 instead of 40.
   There are no trained network weights. H1: drawings and settings were typed as text and picked by looking at
   training images and training accuracy. S1: the points were then moved by a search on training images.

   in:  raw 28x28 uint8 images on standard input, 784 bytes each, no header, until the end
   out: one digit per line
   build: cc -std=c11 -O3 -o H1 H1.c -lm          or: cc -std=c11 -O3 -DS1 -o S1 H1.c -lm
   H1 -c   prints the distance to every digit instead of the answer; H1 -f prints the measured numbers (for checking)

   At the start every drawing is drawn 100 times. The same 252 numbers are measured in each copy and in the image: stroke edge directions by
   zone, and hollows by zone. A digit's distance is the mean over its nearest copies. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* A drawing is its digit, then points xy on a 10x10 grid (x right, y down). A doubled point is a corner; a comma lifts the pen. */
static const char *const DRAW[] = {
#ifndef S1
"0 50 22 15 28 59 77 84 71 50",
"0 70 30 14 28 59 87 83 60 22",
"0 60 13 06 39 77 93 60",
"0 60 32 25 38 59 77 74 52 30",
"1 50 59",
"1 22 50 59,29 89",
"1 30 59",
"2 12 40 71 64 09 09 99",
"2 11 50 82 65 28 09 06 36 78 98",
"2 12 40 71 65 38 19 17 47 99",
"2 11 81 81 19 19 99",
"2 20 50 72 65 48 19 07 26 57 97",
"2 20 40 52 45 09 09 99",
"3 11 50 73 44 44 86 69 29 08",
"3 10 80 80 44 44 86 69 29 08",
"3 12 40 72 64 34 64 87 59 17",
"3 20 50 63 44 44 67 48 19",
"3 10 40 62 44 34 55 77 58 19",
"3 00 60 60 34 34 76 78 49 08",
"4 20 15 15 95,80 79",
"4 60 05 05 95,60 59",
"4 10 14 35 74,80 74 59",
"4 20 04 16 56 82,80 79",
"4 10 13 24 74,70 74 89",
"4 30 14 14 74,60 59",
"5 80 20 20 14 14 64 87 69 08",
"5 80 40 22 34 66 78 59 19 08",
"5 20 14 44 76 68 29 08,20 90",
"5 90 30 24 54 77 58 19",
"5 70 30 22 25 45 66 58 29",
"5 30 34 54 76 58 19,30 90",
"6 60 23 17 49 77 55 17",
"6 40 14 17 49 78 66 36 17",
"6 20 16 39 78 86 55 17",
"6 80 40 15 18 59 87 65 26",
"6 50 23 16 39 57 45 26",
"7 00 90 90 49",
"7 00 90 90 49,25 85",
"7 13 10 80 80 49",
"7 12 30 70 82 55 49",
"7 13 10 80 80 49,24 84",
"7 02 10 80 81 45 39",
"8 71 40 12 44 77 59 27 45 82 71",
"8 80 40 12 44 77 59 27 45 80",
"8 70 30 12 34 87 69 19 17 64 82 70",
"8 60 30 22 44 66 48 27 44 63 60",
"8 81 50 22 34 66 58 28 36 63 90",
"9 82 50 13 45 82 82 79",
"9 81 40 12 34 74 81 81 79",
"9 82 50 13 45 82 85 69 29",
"9 70 32 15 35 72 80 49",
"9 60 30 22 34 53 60 63 49",
"9 60 30 23 34 52 60 60 69",
#else
"0 31 31 26 28 59 85 86 92 31",
"0 80 50 14 28 57 78 85 50 24",
"0 51 13 05 29 85 93 51",
"0 52 31 25 49 49 78 72 52 40",
"1 50 59",
"1 24 50 67,49 89",
"1 30 39",
"2 14 50 60 64 19 19 79",
"2 31 30 82 75 27 18 26 18 78 76",
"2 12 40 80 66 28 27 37 57 88",
"2 01 93 93 07 07 99",
"2 11 50 73 83 39 07 16 44 55 97",
"2 20 41 44 34 27 27 99",
"3 01 50 53 34 34 86 69 29 08",
"3 20 60 60 34 34 74 69 38 28",
"3 12 50 81 56 43 56 66 49 28",
"3 10 51 63 25 25 67 69 39",
"3 12 50 50 62 34 45 75 58 39",
"3 00 81 81 34 34 56 56 59 09",
"4 20 15 15 86,60 59",
"4 60 05 05 76,80 59",
"4 00 13 35 72,80 74 69",
"4 30 05 05 56 92,61 79",
"4 10 33 33 74,50 75 79",
"4 20 03 03 74,50 59",
"5 90 21 21 03 03 64 86 67 17",
"5 60 30 30 34 75 89 59 18 18",
"5 20 04 43 86 68 29 08,21 90",
"5 90 40 22 45 59 59 29",
"5 70 30 31 25 43 66 49 29",
"5 30 34 43 66 48 28,31 90",
"6 72 23 07 69 66 46 07",
"6 41 14 39 69 78 66 16 39",
"6 00 18 39 89 74 73 37",
"6 81 31 03 29 38 97 47 45",
"6 50 24 17 39 57 46 35",
"7 00 91 91 38",
"7 00 70 70 49,25 96",
"7 04 10 60 60 29",
"7 12 40 50 84 57 49",
"7 02 10 80 80 39,14 94",
"7 22 10 91 72 35 39",
"8 82 50 01 34 77 59 37 55 82 82",
"8 60 21 12 34 77 59 36 54 60",
"8 52 30 02 24 87 69 19 25 64 82 52",
"8 70 30 22 44 66 48 37 44 63 70",
"8 81 51 42 33 44 57 28 45 63 90",
"9 72 31 03 44 72 72 79",
"9 73 60 01 44 54 73 73 79",
"9 81 51 23 65 81 83 69 29",
"9 72 32 03 36 74 72 68",
"9 60 30 22 54 42 60 63 49",
"9 70 10 15 55 64 70 70 67",
#endif
};
#ifndef S1
enum { NEAREST = 40 };      /* a digit's distance is the mean over its nearest copies */
#else
enum { NEAREST = 20 };
#endif
enum {
    DRAWINGS = sizeof DRAW / sizeof *DRAW,
    COPIES = 100,           /* each drawing is redrawn this many times with a shaky hand */
    DIRS = 8,               /* stroke edges are sorted into this many directions */
    FINE = 5, COARSE = 2, HOLLOW = 2,                       /* zones a side: two grids for edges, one for hollows */
    LOOK = 24,              /* hollows are looked for on a grid of 24x24 places */
    FEATURES = (FINE * FINE + COARSE * COARSE) * DIRS + 5 * HOLLOW * HOLLOW
};
#define SHAKE 1.0           /* how far each point moves, in grid steps (standard deviation) */
#define PEN 1.3             /* half width of the pen in pixels, */
#define PENVAR .3           /* and how much it varies between copies */
#define MINWIDTH 12         /* smallest ink variance across, in pixels squared, so that a 1 is not blown up to full width */
#define FIELD 2.7           /* hollows are looked for within this many standard deviations */
#define BOLD 1.5            /* ink is multiplied by this before looking for hollows, so that faint strokes still close a loop */
#define PI 3.141592653589793

/* Random numbers: the same stream as numpy.random.default_rng(0).normal(), so that the hand shakes the same way.
   PCG64 generator (128-bit state in two halves) and the 256-step ziggurat method. The start values are what NumPy makes of seed 0. */
static uint64_t hi = 0x1AA1B5345996452D, lo = 0x09585EB7A69561E3;
static const uint64_t INC_HI = 0x418DDADB3AF71A82, INC_LO = 0x588133BC447873A9, MUL_HI = 0x2360ED051FC65DA4, MUL_LO = 0x4385DF649FCCF645;

static uint64_t next(void) {
    uint64_t a = lo >> 32, b = lo & 0xffffffff, c = MUL_LO >> 32, d = MUL_LO & 0xffffffff;
    uint64_t mid = a * d + (b * d >> 32), mid2 = b * c + (mid & 0xffffffff);
    hi = hi * MUL_LO + lo * MUL_HI + a * c + (mid >> 32) + (mid2 >> 32);            /* state = state * MUL + INC */
    lo = lo * MUL_LO + INC_LO;
    hi += INC_HI + (lo < INC_LO);
    uint64_t x = hi ^ lo;
    int r = hi >> 58;
    return x >> r | x << (-r & 63);
}
static double uniform(void) { return (next() >> 11) / 9007199254740992.; }

static double normal(void) {
    static const double R = 3.6541528853610087963519472518, AREA = 0.00492867323399, M = 4503599627370496;
    static double w[256], f[256];
    static uint64_t k[256];
    if (!f[0]) {                                    /* the ziggurat: 256 strips of equal area under the bell curve */
        double x = R, y;
        w[255] = R / M; f[255] = exp(-.5 * R * R); w[0] = AREA / f[255] / M; f[0] = 1; k[0] = R * f[255] / AREA * M;
        for (int i = 254; i; i--) {
            y = sqrt(-2 * log(AREA / x + f[i+1]));
            k[i+1] = y / x * M; w[i] = y / M; f[i] = exp(-.5 * y * y); x = y;
        }
    }
    for (;;) {
        uint64_t r = next(), i = r & 255, a = r >> 9 & 0xfffffffffffff;
        double x = r >> 8 & 1 ? -(a * w[i]) : a * w[i];
        if (a < k[i]) return x;
        if (i) { if ((f[i-1] - f[i]) * uniform() + f[i] < exp(-.5 * x * x)) return x; }
        else for (;;) {
            double p = -log1p(-uniform()) / R, q = -log1p(-uniform());
            if (q + q > p * p) return a >> 8 & 1 ? -(R + p) : R + p;
        }
    }
}

/* One shaky copy of a drawing as a 28x28 picture. */
static void draw(const char *s, double *out) {
    double cx[200], cy[200], x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    int m = 0;
    for (s += 2; *s; ) {
        double x[20], y[20];                        /* the points of a stroke, with one more before and after */
        int px[20], py[20], n = 0;
        for (; *s && *s != ','; s++) if (*s != ' ') n++, px[n] = *s++ - '0', py[n] = *s - '0';
        if (*s) s++;
        for (int i = 1; i <= n; i++) x[i] = px[i] + SHAKE * normal(), y[i] = py[i] + SHAKE * normal();
        for (int i = 1; i <= n; i++) {              /* points typed twice stay together */
            int j = 1;
            while (px[j] != px[i] || py[j] != py[i]) j++;
            x[i] = x[j]; y[i] = y[j];
        }
        x[0] = x[1]; y[0] = y[1]; x[n+1] = x[n]; y[n+1] = y[n];
        for (int i = 1; i < n; i++)                 /* smooth curve through the points, 12 dots between neighbours */
            for (int k = 0; k < 12; k++, m++) {
                double u = k / 12.;
#define CURVE(a, b, c, d) (b + u * ((c - a) / 2 + u * (a - 2.5 * b + 2 * c - d / 2 + u * (1.5 * b - 1.5 * c + (d - a) / 2))))
                cx[m] = CURVE(x[i-1], x[i], x[i+1], x[i+2]); cy[m] = CURVE(y[i-1], y[i], y[i+1], y[i+2]);
            }
        cx[m] = x[n]; cy[m++] = y[n];
    }
    double r = fmax(.6, PEN + PENVAR * normal());
    for (int i = 0; i < m; i++) x0 = fmin(x0, cx[i]), x1 = fmax(x1, cx[i]), y0 = fmin(y0, cy[i]), y1 = fmax(y1, cy[i]);
    double size = fmax(fmax(x1 - x0, y1 - y0), 1e-6);
    for (int p = 0; p < 784; p++) {                 /* longer side 20 pixels, in the middle, soft edge */
        double near = 1e9;
        for (int i = 0; i < m; i++) {
            double dx = (cx[i] - (x0 + x1) / 2) * 20 / size + 13.5 - p % 28, dy = (cy[i] - (y0 + y1) / 2) * 20 / size + 13.5 - p / 28;
            near = fmin(near, dx * dx + dy * dy);
        }
        out[p] = 255 * fmin(fmax(r + .5 - sqrt(near), 0), 1);
    }
}

static double tent(double z) { return fmax(0, 1 - fabs(z)); }
/* How much a place t, in standard deviations from the middle, belongs to zone i of n. */
static double zone(double t, int i, int n, double spacing, double reach) { return tent((t - (i - (n - 1) / 2.) * spacing) / reach); }

/* Edges in n x n zones and 8 directions. */
static double *edges(double *f, int n, double spacing, double reach, double loud, double A[784][DIRS], double *h, double *v) {
    double sum = 0;
    memset(f, 0, n * n * DIRS * sizeof *f);
    for (int p = 0; p < 784; p++)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) {
                double w = zone(v[p], i, n, spacing, reach) * zone(h[p], j, n, spacing, reach);
                if (w > 0) for (int k = 0; k < DIRS; k++) f[(i * n + j) * DIRS + k] += w * A[p][k];
            }
    for (int i = 0; i < n * n * DIRS; i++) sum += f[i];
    for (int i = 0; i < n * n * DIRS; i++) f[i] = loud * sqrt(f[i] / fmax(sum, 1e-6));
    return f + n * n * DIRS;
}

/* What is measured, after removing slant, size and position. */
static void look(const double *in, double *f) {
    double p[30][30] = {{0}}, M = 0, mx = 0, my = 0, xx = 0, xy = 0, yy = 0, A[784][DIRS], h[784], v[784];
    for (int i = 0; i < 784; i++) p[i/28+1][i%28+1] = in[i], M += in[i], mx += in[i] * (i % 28), my += in[i] * (i / 28);
    M = fmax(M, 1); mx /= M; my /= M;
    for (int i = 0; i < 784; i++) {
        double x = i % 28 - mx, y = i / 28 - my;
        xx += in[i] * x * x / M; xy += in[i] * x * y / M; yy += in[i] * y * y / M;
    }
    yy = fmax(yy, 1);
    double slant = xy / yy, sx = sqrt(fmax(xx - xy * slant, MINWIDTH)), sy = sqrt(yy);
    for (int i = 0; i < 784; i++) {
        int r = i / 28 + 1, c = i % 28 + 1;
        double dx = p[r][c+1] - p[r][c-1], dy = p[r+1][c] - p[r-1][c], gx = dx * sx, gy = (dy + slant * dx) * sy;
        double a = atan2(gy, gx) * DIRS / (2 * PI);
        if (a < 0) a += DIRS;
        for (int k = 0; k < DIRS; k++) { double d = fabs(a - k); A[i][k] = hypot(gx, gy) * tent(fmin(d, DIRS - d)); }
        v[i] = (i / 28 - my) / sy; h[i] = (i % 28 - mx - slant * (i / 28 - my)) / sx;
    }
    f = edges(f, FINE, .8, .85, 1, A, h, v);        /* spacing and reach of the zones in standard deviations of the ink, loudness */
    f = edges(f, COARSE, 1.2, 1.2, .6, A, h, v);

    /* hollows: background with ink on all four sides, or on all sides but one */
    double I[LOOK][LOOK], side[4][LOOK][LOOK], t[LOOK];
    for (int i = 0; i < LOOK; i++) t[i] = ((i + .5) / (LOOK / 2) - 1) * FIELD;
    for (int i = 0; i < LOOK; i++)
        for (int j = 0; j < LOOK; j++) {
            double x = fmin(fmax(t[j] * sx + slant * t[i] * sy + mx, 0), 26.99), y = fmin(fmax(t[i] * sy + my, 0), 26.99);
            int a = x, b = y;
            double fx = x - a, fy = y - b;
            I[i][j] = fmin(((p[b+1][a+1] * (1-fx) + p[b+1][a+2] * fx) * (1-fy) + (p[b+2][a+1] * (1-fx) + p[b+2][a+2] * fx) * fy) / 255 * BOLD, 1);
        }
    for (int i = 0; i < LOOK; i++) {                /* most ink met so far, coming from the left, right, top, bottom */
        double l = 0, r = 0, u = 0, d = 0;
        for (int j = 0, e = LOOK - 1; j < LOOK; j++, e--) {
            side[0][i][j] = l = fmax(l, I[i][j]); side[1][i][e] = r = fmax(r, I[i][e]);
            side[2][j][i] = u = fmax(u, I[j][i]); side[3][e][i] = d = fmax(d, I[e][i]);
        }
    }
    for (int k = 0; k < 5; k++)                     /* 0: ink on all four sides; 1 to 4: open to the left, right, top, bottom */
        for (int r = 0; r < HOLLOW; r++)
            for (int c = 0; c < HOLLOW; c++) {
                double sum = 0;
                for (int i = 0; i < LOOK; i++)
                    for (int j = 0; j < LOOK; j++) {
                        double w = (1 - I[i][j]) * zone(t[i], r, HOLLOW, 1.3, 1.5) * zone(t[j], c, HOLLOW, 1.3, 1.5);
                        for (int q = 0; q < 4; q++) w *= k == q + 1 ? 1 - side[q][i][j] : side[q][i][j];
                        sum += w;
                    }
                *f++ = .35 * sqrt(sum / 144);
            }
}

static double copy[DRAWINGS][FEATURES][COPIES];

int main(int argc, char **argv) {
    unsigned char in[784];
    double ink[784], f[FEATURES];
    int show = argc > 1 ? argv[1][1] : 0;
    for (int d = 0; d < DRAWINGS; d++)
        for (int k = 0; k < COPIES; k++) {
            draw(DRAW[d], ink); look(ink, f);
            for (int i = 0; i < FEATURES; i++) copy[d][i][k] = f[i];
        }
    while (fread(in, 1, 784, stdin) == 784) {       /* fread waits for the whole image, even if a pipe delivers it in pieces */
        double near[10][NEAREST], best = INFINITY;
        int digit = 0;
        for (int i = 0; i < 784; i++) ink[i] = in[i];
        look(ink, f);
        for (int d = 0; d < 10; d++) for (int i = 0; i < NEAREST; i++) near[d][i] = INFINITY;
        for (int d = 0; d < DRAWINGS; d++) {
            double D[COPIES] = {0}, *n = near[DRAW[d][0] - '0'];
            for (int i = 0; i < FEATURES; i++) for (int k = 0; k < COPIES; k++) D[k] += (f[i] - copy[d][i][k]) * (f[i] - copy[d][i][k]);
            for (int k = 0; k < COPIES; k++) {      /* keep the nearest, sorted */
                int i = NEAREST - 1;
                if (!(D[k] < n[i])) continue;
                for (; i && n[i-1] > D[k]; i--) n[i] = n[i-1];
                n[i] = D[k];
            }
        }
        for (int d = 0; d < 10; d++) {
            double mean = 0;
            for (int i = 0; i < NEAREST; i++) mean += near[d][i] / NEAREST;
            if (mean < best) best = mean, digit = d;
            if (show == 'c') printf("%.9g%c", mean, d < 9 ? ' ' : '\n');
        }
        if (show == 'f') for (int i = 0; i < FEATURES; i++) printf("%.9g%c", f[i], i < FEATURES - 1 ? ' ' : '\n');
        if (!show) printf("%d\n", digit);
    }
    return 0;
}
