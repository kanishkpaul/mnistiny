/* Reads handwritten digits by redrawing them. C port of inkfit.py: same drawings, same settings, same method.
   There are no trained network weights: every number is a point of a pen drawing or a setting named below. The drawings and settings were typed
   as text and picked by looking at training images and training accuracy.

   in:  raw 28x28 uint8 images on standard input, 784 bytes each, no header, until the end
   out: one digit per line
   build: cc -std=c11 -O3 -o inkfit inkfit.c -lm
   inkfit -c   prints the cost of every drawing instead of the digit (for checking)

   Each drawing is laid over the ink, bent until it explains the ink, and drawn again. The digit whose drawing explains the ink best with the
   least bending is the answer. */
#include <math.h>
#include <stdio.h>
#include <string.h>

/* A drawing is its digit, then points x,y (x to the right, y down, grid 0..20) joined by a smooth curve. '/' lifts the pen and starts a new stroke.
   The same point in two strokes is one point, so strokes stay joined there and the pen may turn a corner.
   A stroke that ends where it began is a closed loop. */
static const char *const DRAW[] = {
"0: 9,0 3,3 1,10 3,17 8,20 14,17 16,10 14,3 9,0",
"0: 12,2 6,3 2,9 2,16 6,20 12,17 16,10 14,3 9,0",
"1: 8,0 8,7 8,13 8,20",
"1: 4,5 8,0 / 8,0 8,10 8,20",
"1: 4,4 9,0 / 9,0 9,10 9,20 / 3,20 9,20 15,20",
"2: 2,5 5,1 11,0 15,5 12,11 7,16 1,20 / 1,20 9,19 17,20",
"2: 4,3 9,0 14,3 13,10 7,17 2,18 2,13 8,13 12,17 17,18",
"2: 2,4 7,0 11,4 9,11 6,16 / 0,18 6,16 18,14",
"2: 4,4 9,0 14,3 12,10 5,19 1,17 3,13 9,14 14,16",
"3: 4,2 10,0 14,3 9,8 / 9,8 13,11 12,17 6,20 0,19",
"3: 3,3 8,0 13,3 11,8 7,9 / 7,9 13,11 14,16 8,20 2,18 2,14",
"3: 4,2 10,0 15,3 5,9 / 5,9 14,9 17,14 10,19 0,20",
"3: 6,4 12,0 16,3 12,8 8,9 / 8,9 13,12 11,18 5,20 1,17",
"3: 4,3 8,0 12,3 10,7 7,9 / 7,9 11,11 12,15 8,20 3,19",
"3: 3,3 8,0 13,3 11,8 6,10 5,8 9,9 14,13 12,18 6,20 1,17",
"4: 3,1 2,6 3,10 8,11 14,9 / 14,0 14,9 13,20",
"4: 12,0 7,5 1,12 / 1,12 12,12 17,12 / 12,0 12,12 12,20",
"4: 5,0 1,11 / 1,11 11,11 17,10 / 13,4 11,11 9,20",
"4: 9,0 6,4 2,9 / 2,9 10,9 13,9 / 9,0 10,9 11,20",
"4: 6,0 1,12 / 1,12 12,12 19,12 / 12,5 12,12 11,20",
"5: 17,0 10,1 6,5 10,10 12,15 8,20 1,18",
"5: 16,0 8,1 4,7 10,8 14,13 9,20 2,18",
"5: 5,1 11,1 18,0 / 5,1 4,8 / 4,8 10,7 14,12 11,18 6,20 1,17",
"5: 15,0 6,1 / 6,1 5,8 / 5,8 11,8 14,13 9,20 2,18 1,14",
"6: 8,0 4,7 2,14 5,20 11,19 13,14 8,12 3,16",
"6: 10,0 5,5 2,12 4,18 9,20 13,16 11,12 6,12 3,15",
"7: 1,2 8,2 15,1 / 15,1 11,8 8,14 7,20",
"7: 1,2 8,2 15,1 / 15,1 9,10 5,20 / 4,10 9,10 14,10",
"7: 1,2 7,3 13,3 / 13,3 13,11 12,20 / 3,11 13,11 18,11",
"7: 1,9 3,2 / 3,2 9,2 14,2 / 14,2 13,11 11,20",
"7: 2,7 3,2 / 3,2 9,2 14,2 / 14,2 12,11 10,20 / 6,11 12,11 17,10",
"8: 14,3 9,0 4,4 8,9 12,14 8,20 3,16 7,10 14,3",
"8: 10,10 14,5 9,0 3,4 5,10 / 5,10 10,10 16,14 9,20 1,16 5,10",
"8: 9,3 4,2 4,6 8,10 11,15 7,20 4,15 8,10 15,1",
"8: 7,12 2,5 8,0 13,5 7,12 5,17 8,20 10,17 7,12",
"8: 14,1 8,0 3,4 8,9 13,15 8,20 3,16 8,10 12,6",
"9: 13,3 8,0 3,4 4,9 9,9 13,3 / 13,3 12,11 11,20",
"9: 13,3 8,0 3,4 4,9 9,9 13,3 / 13,3 13,11 10,18 3,19",
"9: 12,3 8,0 4,3 6,7 12,3 / 12,3 11,11 10,20",
};
enum {
    DRAWINGS = sizeof DRAW / sizeof *DRAW,
    MAXP = 12,      /* most points in one drawing */
    MAXS = 900,     /* most samples along one drawing while it is prepared */
    WIN = 22,       /* digits fit 20x20: a 22x22 window of the image is enough */
    BEADS = 32,     /* beads along a drawing */
    ROUNDS = 12     /* rounds of laying the drawing over the ink */
};
#define START 4.0   /* bead width in the first round, pixels */
#define END .8      /* smallest bead width in the last round, pixels */
#define PEN .32     /* bead width in the last round as a share of the pen width measured in the image */
#define ALONG .8    /* how much the direction of a stroke counts when ink is given to beads */
#define STRAY .05   /* share of ink that may belong to nothing */
#define FACTS 40.   /* how many independent pieces of evidence the ink of one image is worth */
#define SHIFT 1.    /* free moves of a whole drawing, in pixels at its rim: shift, */
#define WIDEN 2.    /* wider or narrower, */
#define LEAN 4.     /* slant, */
#define TILT 1.     /* tilt of the horizontals, */
#define TALLER 1.5  /* taller or shorter */
#define BEND 1.3    /* size of a bend, pixels */
#define REACH 6.    /* distance over which points bend together, pixels */
#define WOBBLE .5   /* free wobble of a single point, pixels */
#define REDRAW .6   /* weight of the difference between the image and the drawing drawn again with the measured pen */
#define TAU 6.283185307179586

/* A prepared drawing. Bead b lies at sum B[b][i]*point[i], and the stroke runs along sum D[b][i]*point[i] there.
   Kept in 32 bits because the Python does so: both programs then start from the same numbers. The Python also reads the images in 32 bits;
   here that part is done in 64 bits, which keeps rounding out of the way (costs agree to about 0.0002). */
typedef struct {
    int digit, n;                               /* n points */
    float at[2][MAXP];                          /* the points: x, y */
    float B[BEADS][MAXP], D[BEADS][MAXP];
    float stiff[2][MAXP][MAXP];                 /* how stiffly the points resist moving in x and in y */
    float gap;                                  /* distance between beads */
} Drawing;
static Drawing drawing[DRAWINGS];

/* Solves A z = r for a symmetric positive definite A, by Cholesky. A and r are overwritten, r becomes z. */
static void solve(int n, double A[MAXP][MAXP], double r[MAXP]) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j <= i; j++) {
            double s = A[i][j];
            for (int k = 0; k < j; k++) s -= A[i][k] * A[j][k];
            A[i][j] = i == j ? sqrt(s) : s / A[j][j];
        }
        for (int k = 0; k < i; k++) r[i] -= A[i][k] * r[k];
        r[i] /= A[i][i];
    }
    for (int i = n; i--; r[i] /= A[i][i])
        for (int k = i + 1; k < n; k++) r[i] -= A[k][i] * r[k];
}

/* Turns one typed drawing into beads, stroke directions and stiffness. */
static void prepare(const char *s, Drawing *d) {
    static double B[MAXS][MAXP], D[MAXS][MAXP], X[MAXS], Y[MAXS], L[MAXS];      /* samples: 40 between neighbouring points */
    double px[MAXP], py[MAXP];
    int n = 0, m = 0, used;
    memset(B, 0, sizeof B); memset(D, 0, sizeof D); memset(d, 0, sizeof *d);
    sscanf(s, "%d:%n", &d->digit, &used);
    for (s += used; *s; ) {
        int S[MAXP + 2], k = 0, x, y;                               /* the points of this stroke, by number */
        while (sscanf(s, "%d,%d%n", &x, &y, &used) == 2) {
            int i = 0;
            while (i < n && (px[i] != x || py[i] != y)) i++;
            if (i == n) px[n] = x, py[n++] = y;
            S[k++] = i; s += used;
        }
        while (*s == ' ' || *s == '/') s++;
        double P[MAXP + 4][MAXP] = {{0}};                           /* rows: the stroke's points, with one more before and after */
        for (int i = 0; i < k; i++) P[i + 1][S[i]] = 1;
        for (int i = 0; i < n; i++)
            if (S[0] == S[k - 1]) P[0][i] = P[k - 1][i], P[k + 1][i] = P[2][i];         /* closed: goes round */
            else P[0][i] = 2 * P[1][i] - P[2][i], P[k + 1][i] = 2 * P[k][i] - P[k - 1][i];
        for (int q = 0; q <= 40 * (k - 1); q++, m++) {              /* Catmull-Rom curve */
            double u = q * (1. / 40), t, len = 0;
            int i = u < k - 2 ? (int)u : k - 2;
            t = u - i;
            X[m] = Y[m] = 0;
            for (int j = 0; j < n; j++) {
                double a = P[i][j], b = P[i + 1][j], c = P[i + 2][j], e = P[i + 3][j];
                B[m][j] = .5 * (2*b + (c - a)*t + (2*a - 5*b + 4*c - e)*(t*t) + (3*b - a - 3*c + e)*(t*t*t));
                D[m][j] = .5 * (c - a) + (2*a - 5*b + 4*c - e)*t + 1.5*(3*b - a - 3*c + e)*(t*t);
                X[m] += B[m][j] * px[j]; Y[m] += B[m][j] * py[j];
            }
            if (q) len = hypot(X[m] - X[m-1], Y[m] - Y[m-1]);
            L[m] = (m ? L[m-1] : 0) + len;                          /* length drawn so far */
        }
    }
    /* beads at equal steps along the drawing; the longer side becomes 20 pixels; the mean of the beads becomes 0,0 */
    double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, mx = 0, my = 0, bx[BEADS], by[BEADS], gap[BEADS];
    for (int i = 0; i < m; i++) x0 = fmin(x0, X[i]), x1 = fmax(x1, X[i]), y0 = fmin(y0, Y[i]), y1 = fmax(y1, Y[i]);
    double scale = 20 / fmax(x1 - x0, y1 - y0);
    for (int b = 0, j = 0; b < BEADS; b++) {
        while (L[j] < (b + .5) / BEADS * L[m-1]) j++;
        for (int i = 0; i < n; i++) d->B[b][i] = B[j][i], d->D[b][i] = D[j][i];
        bx[b] = X[j]; by[b] = Y[j]; mx += X[j] / BEADS; my += Y[j] / BEADS;
    }
    for (int i = 0; i < n; i++) d->at[0][i] = px[i] = (px[i] - mx) * scale, d->at[1][i] = py[i] = (py[i] - my) * scale;
    /* stiffness = inverse of how freely the points move together */
    for (int v = 0; v < 2; v++)
        for (int c = 0; c < n; c++) {
            double G[MAXP][MAXP], r[MAXP] = {0};
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) {
                    double dx = px[i] - px[j], dy = py[i] - py[j], xx = px[i] * px[j] / 100, yy = py[i] * py[j] / 100;
                    G[i][j] = BEND*BEND * exp(-(dx*dx + dy*dy) / 2 / (REACH*REACH)) + WOBBLE*WOBBLE * (i == j) + SHIFT*SHIFT
                            + (v ? TILT*TILT * xx + TALLER*TALLER * yy : WIDEN*WIDEN * xx + LEAN*LEAN * yy);
                }
            r[c] = 1;
            solve(n, G, r);
            for (int i = 0; i < n; i++) d->stiff[v][i][c] = r[i];
        }
    /* middle one of the 31 distances between neighbouring beads */
    for (int b = 0; b < BEADS - 1; b++) {
        double g = scale * hypot(bx[b+1] - bx[b], by[b+1] - by[b]);
        int i = b;
        for (; i && gap[i-1] > g; i--) gap[i] = gap[i-1];
        gap[i] = g;
    }
    d->n = n; d->gap = gap[(BEADS - 1) / 2];
}

/* What is measured in an image. Positions are counted from the centre of the ink. */
typedef struct { double ink, share, c, s; int row, col; } Pixel;      /* ink, share of all ink, direction of the stroke here (cos and sin of twice the angle) */
static double image[WIN][WIN];                /* the window, ink 0..1 */
static Pixel pixel[WIN * WIN];              /* its pixels that hold ink */
static int pixels;
static double xs[WIN], ys[WIN];               /* positions of its columns and rows */
static double varx, vary, covxy, pen;         /* spread of the ink; pen width */

static void smooth(double z[30][30]) {        /* 1 2 1 blur both ways; z has an empty rim */
    double h[30][30] = {{0}};
    for (int i = 1; i < 29; i++) for (int j = 0; j < 30; j++) h[i][j] = z[i-1][j] + 2 * z[i][j] + z[i+1][j];
    for (int i = 1; i < 29; i++) for (int j = 1; j < 29; j++) z[i][j] = (h[i][j-1] + 2 * h[i][j] + h[i][j+1]) / 16;
}

static void measure(const unsigned char *in) {
    double I[30][30] = {{0}}, q[30][30], c[30][30] = {{0}}, s[30][30] = {{0}}, t[30][30] = {{0}};
    double sum = 0, mx = 0, my = 0, edge = 0;
    int top = 28, left = 28;
    for (int i = 0; i < 28; i++)
        for (int j = 0; j < 28; j++) {
            double v = I[i+1][j+1] = in[28 * i + j] / 255.;
            sum += v; mx += v * j; my += v * i;
            if (v > 0) { if (i < top) top = i; if (j < left) left = j; }
        }
    if (top == 28) top = left = 0;          /* no ink at all */
    mx /= sum; my /= sum; varx = vary = covxy = 0;
    for (int i = 0; i < 28; i++)
        for (int j = 0; j < 28; j++) {
            double w = I[i+1][j+1] / sum, x = j - mx, y = i - my;
            varx += w * x * x; vary += w * y * y; covxy += w * x * y;
        }
    memcpy(q, I, sizeof q);
    smooth(q);
    for (int i = 1; i < 29; i++)
        for (int j = 1; j < 29; j++) {
            double dx = (q[i][j+1] - q[i][j-1]) / 2, dy = (q[i+1][j] - q[i-1][j]) / 2;
            c[i][j] = dy*dy - dx*dx; s[i][j] = -2*dx*dy; t[i][j] = dx*dx + dy*dy;
            edge += sqrt(t[i][j]);
        }
    smooth(c); smooth(c); smooth(s); smooth(s); smooth(t); smooth(t);
    pen = 2 * sum / edge;                   /* 2 * area / outline */
    top = top < 1 ? 0 : top > 7 ? 6 : top - 1; left = left < 1 ? 0 : left > 7 ? 6 : left - 1;
    pixels = 0;
    for (int i = 0; i < WIN; i++) {
        xs[i] = left + i - mx; ys[i] = top + i - my;
        for (int j = 0; j < WIN; j++) {
            int a = top + i + 1, b = left + j + 1;
            image[i][j] = I[a][b];
            if (I[a][b] > 0) pixel[pixels++] = (Pixel){I[a][b], I[a][b] / sum, c[a][b] / (t[a][b] + 1e-3), s[a][b] / (t[a][b] + 1e-3), i, j};
        }
    }
}

/* Cost of explaining the measured image with one drawing. */
static double cost(const Drawing *d) {
    const int n = d->n;
    double h[2][MAXP], Y[2][MAXP], *hx = h[0], *hy = h[1];      /* the typed points; the bent points */
    double rest[BEADS], hold[2][MAXP];
    double Vx = 0, Vy = 0, m = 0;
    for (int i = 0; i < n; i++) h[0][i] = d->at[0][i], h[1][i] = d->at[1][i];
    for (int b = 0; b < BEADS; b++) {
        double x = 0, y = 0, tx = 0, ty = 0;
        for (int i = 0; i < n; i++) x += d->B[b][i] * hx[i], y += d->B[b][i] * hy[i], tx += d->D[b][i] * hx[i], ty += d->D[b][i] * hy[i];
        Vx += x * x / BEADS; Vy += y * y / BEADS; m += x * y / BEADS;
        rest[b] = sqrt(tx * tx + ty * ty);
    }
    m /= Vy;
    /* start: lean and stretch the drawing so that its spread matches the spread of the ink */
    double tall = sqrt(vary / Vy), lean = covxy / (tall * Vy), wide = varx - lean * lean * Vy;
    wide = sqrt((wide < .3 ? .3 : wide) / (Vx - m * m * Vy + .3));
    for (int i = 0; i < n; i++) {
        Y[0][i] = wide * (hx[i] - m * hy[i]) + lean * hy[i]; Y[1][i] = tall * hy[i];
        hold[0][i] = hold[1][i] = 0;
        for (int j = 0; j < n; j++) hold[0][i] += d->stiff[0][i][j] * hx[j], hold[1][i] += d->stiff[1][i][j] * hy[j];
    }
    double end = PEN * pen, miss = 0, bend = 0, differ = 0;
    if (end < END) end = END;
    for (int round = 0; ; round++) {
        /* lay beads of width w along the bent drawing; a wide bead covers a cloud of pixels, a narrow one only the line */
        double w = round < ROUNDS ? START * pow(end / START, round / (ROUNDS - 1.)) : end;
        double C[BEADS], S[BEADS], stretch[BEADS], mean = 0;
        double gx[WIN][BEADS], gy[WIN][BEADS], ey[WIN][BEADS];        /* how much of each bead falls on a column, on a row; the same with its share of the ink */
        for (int b = 0; b < BEADS; b++) {
            double x = 0, y = 0, tx = 0, ty = 0, q;
            for (int i = 0; i < n; i++) x += d->B[b][i] * Y[0][i], y += d->B[b][i] * Y[1][i], tx += d->D[b][i] * Y[0][i], ty += d->D[b][i] * Y[1][i];
            q = tx * tx + ty * ty;
            stretch[b] = sqrt(q) / rest[b]; mean += stretch[b] / BEADS;
            q += 1e-6; C[b] = (tx * tx - ty * ty) / q; S[b] = 2 * tx * ty / q;
            for (int k = 0; k < WIN; k++) {
                gx[k][b] = exp(-(xs[k] - x) * (xs[k] - x) / (2 * w * w));
                gy[k][b] = exp(-(ys[k] - y) * (ys[k] - y) / (2 * w * w));
            }
        }
        for (int k = 0; k < WIN; k++) for (int b = 0; b < BEADS; b++) ey[k][b] = gy[k][b] * (stretch[b] / mean) / (TAU * BEADS * w * w);

        /* share the ink of every pixel out over the beads that expect it: N = ink given to a bead, Nx, Ny = the same times position */
        double N[BEADS] = {0}, Nx[BEADS] = {0}, Ny[BEADS] = {0};
        for (const Pixel *p = pixel; p < pixel + pixels; p++) {
            double z[BEADS], F = 0;
            for (int b = 0; b < BEADS; b++) z[b] = ey[p->row][b] * gx[p->col][b] * (1 + ALONG * (p->c * C[b] + p->s * S[b]));
            for (int b = 0; b < BEADS; b++) F += z[b];
            F = F * (1 - STRAY) + STRAY / 400;
            if (round == ROUNDS) { miss -= p->share * log(F); continue; }
            double R = p->share / F * (1 - STRAY), x = R * xs[p->col], y = R * ys[p->row];
            for (int b = 0; b < BEADS; b++) N[b] += z[b] * R, Nx[b] += z[b] * x, Ny[b] += z[b] * y;
        }
        if (round == ROUNDS) {
            /* draw the bent drawing again with the measured pen and compare it with the image */
            for (int i = 0; i < WIN; i++)
                for (int j = 0; j < WIN; j++) {
                    double v = 0;
                    for (int b = 0; b < BEADS; b++) v += gy[i][b] * gx[j][b] * (stretch[b] * d->gap);
                    v = pen * v / (TAU * end * end);
                    if (v > 1) v = 1;
                    differ += (image[i][j] - v) * (image[i][j] - v);
                }
            break;
        }
        /* move the points: every bead is pulled to its ink, the stiffness pulls the points back to the drawing */
        for (int v = 0; v < 2; v++) {
            double A[MAXP][MAXP], g = FACTS / (w * w);
            for (int i = 0; i < n; i++) {
                Y[v][i] = hold[v][i];
                for (int b = 0; b < BEADS; b++) Y[v][i] += d->B[b][i] * (v ? Ny : Nx)[b] * g;
                for (int j = 0; j <= i; j++) {
                    A[i][j] = d->stiff[v][i][j];
                    for (int b = 0; b < BEADS; b++) A[i][j] += d->B[b][i] * (N[b] * g) * d->B[b][j];
                }
            }
            solve(n, A, Y[v]);
        }
    }
    for (int v = 0; v < 2; v++)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) bend += (Y[v][i] - h[v][i]) * d->stiff[v][i][j] * (Y[v][j] - h[v][j]) / 2;
    return FACTS * miss + bend + REDRAW * differ / pen;
}

int main(int argc, char **argv) {
    unsigned char in[784];
    int show = argc > 1 && !strcmp(argv[1], "-c");
    for (int i = 0; i < DRAWINGS; i++) prepare(DRAW[i], &drawing[i]);
    while (fread(in, 1, 784, stdin) == 784) {       /* fread waits for the whole image, even if a pipe delivers it in pieces */
        double best = INFINITY;
        int digit = 0;
        measure(in);
        for (int i = 0; i < DRAWINGS; i++) {
            double c = cost(&drawing[i]);
            if (c < best) best = c, digit = drawing[i].digit;
            if (show) printf("%.9g%c", c, i < DRAWINGS - 1 ? ' ' : '\n');
        }
        if (!show) printf("%d\n", digit);
    }
    return 0;
}
