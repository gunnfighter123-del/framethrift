// SPDX-License-Identifier: GPL-2.0-or-later
// The per-pixel loops of framethrift. framethrift.py does the same in numpy or Cycles when this is not available.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
typedef struct { float c[4], b[3]; } V;
static void one(const V *p, int64_t id, int flat, int W, int H, float *z, int64_t *ib, float *ub, float *vb) {
    float iw[3], sx[3], sy[3];
    for (int k = 0; k < 3; k++) { iw[k] = 1 / p[k].c[3]; sx[k] = (p[k].c[0] * iw[k] * .5f + .5f) * W - .5f; sy[k] = (.5f - p[k].c[1] * iw[k] * .5f) * H - .5f; }
    float mx = fminf(sx[0], fminf(sx[1], sx[2])), Mx = fmaxf(sx[0], fmaxf(sx[1], sx[2])), my = fminf(sy[0], fminf(sy[1], sy[2])), My = fmaxf(sy[0], fmaxf(sy[1], sy[2]));
    int x0 = (int)ceilf(fmaxf(mx, 0)), x1 = (int)floorf(fminf(Mx, W - 1)), y0 = (int)ceilf(fmaxf(my, 0)), y1 = (int)floorf(fminf(My, H - 1));
    if (x1 < x0 || y1 < y0) return;
    float A = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]); if (fabsf(A) < 1e-12f) return;
    float r = 1 / A;
    for (int y = y0; y <= y1; y++) for (int x = x0; x <= x1; x++) {
        float l1 = ((x - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (y - sy[0])) * r, l2 = ((sx[1] - sx[0]) * (y - sy[0]) - (x - sx[0]) * (sy[1] - sy[0])) * r, l0 = 1 - l1 - l2;
        if (l0 < -1e-5f || l1 < -1e-5f || l2 < -1e-5f) continue;
        l0 *= iw[0]; l1 *= iw[1]; l2 *= iw[2]; float d = 1 / (l0 + l1 + l2); int64_t i = (int64_t)y * W + x;
        float far = flat ? l0 * p[0].c[2] + l1 * p[1].c[2] + l2 * p[2].c[2] : d;     // without perspective w says nothing about distance
        if (far < z[i]) { z[i] = far; ib[i] = id; ub[i] = (l0 * p[0].b[0] + l1 * p[1].b[0] + l2 * p[2].b[0]) * d; vb[i] = (l0 * p[0].b[1] + l1 * p[1].b[1] + l2 * p[2].b[1]) * d; }
    }
}
API void raster(const float *tri, int64_t n, const float *M, int W, int H, int64_t *ib, float *ub, float *vb) {
    float *z = malloc(sizeof(float) * W * H);
    int flat = M[12] == 0 && M[13] == 0 && M[14] == 0;
    for (int64_t i = 0; i < (int64_t)W * H; i++) { z[i] = INFINITY; ib[i] = -1; ub[i] = vb[i] = 0; }
    for (int64_t t = 0; t < n; t++) {
        V p[3]; int l = 1, R = 1, u = 1, o = 1, f = 1, in = 0; float d[3];
        for (int k = 0; k < 3; k++) {
            const float *q = tri + t * 9 + k * 3; float *c = p[k].c;
            for (int j = 0; j < 4; j++) c[j] = M[j * 4] * q[0] + M[j * 4 + 1] * q[1] + M[j * 4 + 2] * q[2] + M[j * 4 + 3];
            for (int j = 0; j < 3; j++) p[k].b[j] = j == k;
            l &= c[0] < -c[3]; R &= c[0] > c[3]; u &= c[1] < -c[3]; o &= c[1] > c[3]; f &= c[2] > c[3]; d[k] = c[2] + c[3]; in += d[k] > 0;
        }
        if (l | R | u | o | f || !in) continue;
        if (in == 3) { one(p, t, flat, W, H, z, ib, ub, vb); continue; }
        V g[4]; int m = 0;
        for (int k = 0; k < 3; k++) {
            int j = (k + 1) % 3; if (d[k] > 0) g[m++] = p[k];
            if ((d[k] > 0) != (d[j] > 0)) { float s = d[k] / (d[k] - d[j]); for (int e = 0; e < 4; e++) g[m].c[e] = p[k].c[e] + s * (p[j].c[e] - p[k].c[e]); for (int e = 0; e < 3; e++) g[m].b[e] = p[k].b[e] + s * (p[j].b[e] - p[k].b[e]); m++; }
        }
        for (int k = 1; k + 1 < m; k++) { V h[3] = {g[0], g[k], g[k + 1]}; one(h, t, flat, W, H, z, ib, ub, vb); }
    }
    free(z);
}

// Catmull-Rom lookup, clamped to the range of the four nearest pixels
API void sample(const float *img, int W, int H, int C, const float *px, const float *py, int64_t n, float *out) {
    for (int64_t k = 0; k < n; k++) {
        float fx0 = floorf(px[k]), fy0 = floorf(py[k]), t[2] = {px[k] - fx0, py[k] - fy0}, w[2][4];
        int x0 = (int)fx0, y0 = (int)fy0;
        for (int a = 0; a < 2; a++) {
            float s = t[a];
            w[a][0] = ((-.5f * s + 1) * s - .5f) * s; w[a][1] = (1.5f * s - 2.5f) * s * s + 1;
            w[a][2] = ((-1.5f * s + 2) * s + .5f) * s; w[a][3] = (.5f * s - .5f) * s * s;
        }
        for (int c = 0; c < C; c++) {
            float v = 0, lo = INFINITY, hi = -INFINITY;
            for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) {
                int x = x0 + i - 1, y = y0 + j - 1;
                x = x < 0 ? 0 : x >= W ? W - 1 : x; y = y < 0 ? 0 : y >= H ? H - 1 : y;
                float q = img[((int64_t)y * W + x) * C + c];
                v += q * w[0][i] * w[1][j];
                if ((i == 1 || i == 2) && (j == 1 || j == 2)) { lo = q < lo ? q : lo; hi = q > hi ? q : hi; }
            }
            out[k * C + c] = v < lo ? lo : v > hi ? hi : v;
        }
    }
}

// separable box blur; the window shrinks at the image border
API void blur(const float *in, int W, int H, int C, int r, float *out) {
    int64_t S = (int64_t)W * C;
    double *s = calloc(S > C ? S : C, sizeof(double));
    float *t = malloc(sizeof(float) * S * H);
    for (int y = 0; y < r && y < H; y++) for (int64_t x = 0; x < S; x++) s[x] += in[y * S + x];
    for (int y = 0; y < H; y++) {
        int a = y - r - 1, b = y + r, lo = y - r < 0 ? 0 : y - r, hi = b >= H ? H - 1 : b;
        if (b < H) for (int64_t x = 0; x < S; x++) s[x] += in[b * S + x];
        if (a >= 0) for (int64_t x = 0; x < S; x++) s[x] -= in[a * S + x];
        double k = 1. / (hi - lo + 1);
        for (int64_t x = 0; x < S; x++) t[y * S + x] = (float)(s[x] * k);
    }
    for (int y = 0; y < H; y++) {
        const float *q = t + y * S; float *o = out + y * S;
        for (int c = 0; c < C; c++) {
            double m = 0;
            for (int x = 0; x < r && x < W; x++) m += q[x * C + c];
            for (int x = 0; x < W; x++) {
                int a = x - r - 1, b = x + r, lo = x - r < 0 ? 0 : x - r, hi = b >= W ? W - 1 : b;
                if (b < W) m += q[b * C + c];
                if (a >= 0) m -= q[a * C + c];
                o[x * C + c] = (float)(m / (hi - lo + 1));
            }
        }
    }
    free(s); free(t);
}
