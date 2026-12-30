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
typedef struct { double c[4], b[3]; } V;
// In double: a wall that passes close to the camera is a huge sliver on the screen, and in single precision its corners
// cancel out and points end up many pixels away.
// A large triangle covers little of its box: solve for the ends of a row. Never too narrow, the test per pixel stays exact.
// With spots in a pixel the row is a band ya..yb, wider by m on both sides.
static inline int ends(double A, const double *sx, const double *sy, double ya, double yb, int x0, int x1, double m, int *a, int *b) {
    *a = x0; *b = x1;
    if (x1 - x0 <= 8) return 1;
    double r = 1 / A, bx = (sy[2] - sy[0]) * r, by = -(sx[2] - sx[0]) * r, cx = -(sy[1] - sy[0]) * r, cy = (sx[1] - sx[0]) * r;
    double dx[3] = {-bx - cx, bx, cx}, dy[3] = {-by - cy, by, cy}, lo = (double)x0, hi = (double)x1;
    double c1 = -sx[0] * bx - sy[0] * by, c2 = -sx[0] * cx - sy[0] * cy, c[3] = {1 - c1 - c2, c1, c2};
    for (int k = 0; k < 3; k++) {
        if (fabs(dx[k]) < 1e-7) continue;
        double top = c[k] + fmax(dy[k] * ya, dy[k] * yb), big = fabs(sx[0] * dx[k]) + fabs(dy[k]) * (fabs(sy[0]) + fabs(yb)) + 1;
        double s = (-1e-5 - top) / dx[k], e = 2 + m + 1e-12 * big / fabs(dx[k]);        // e: rounding
        if (dx[k] > 0) lo = fmax(lo, s - e); else hi = fmin(hi, s + e);
    }
    *a = (int)lo; *b = (int)hi;
    return hi >= lo;
}
static void one(const V *p, int64_t id, int flat, int W, int H, float *z, int64_t *ib, float *ub, float *vb) {
    double iw[3], sx[3], sy[3];
    for (int k = 0; k < 3; k++) { iw[k] = 1 / p[k].c[3]; sx[k] = (p[k].c[0] * iw[k] * .5 + .5) * W - .5; sy[k] = (.5 - p[k].c[1] * iw[k] * .5) * H - .5; }
    double mx = fmin(sx[0], fmin(sx[1], sx[2])), Mx = fmax(sx[0], fmax(sx[1], sx[2])), my = fmin(sy[0], fmin(sy[1], sy[2])), My = fmax(sy[0], fmax(sy[1], sy[2]));
    int x0 = (int)ceil(fmax(mx, 0)), x1 = (int)floor(fmin(Mx, W - 1)), y0 = (int)ceil(fmax(my, 0)), y1 = (int)floor(fmin(My, H - 1));
    if (x1 < x0 || y1 < y0) return;
    double A = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]); if (fabs(A) < 1e-12) return;
    double r = 1 / A;
    for (int y = y0; y <= y1; y++) {
        int a, b; if (!ends(A, sx, sy, y, y, x0, x1, 0, &a, &b)) continue;
        for (int x = a; x <= b; x++) {
        double l1 = ((x - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (y - sy[0])) * r, l2 = ((sx[1] - sx[0]) * (y - sy[0]) - (x - sx[0]) * (sy[1] - sy[0])) * r, l0 = 1 - l1 - l2;
        if (l0 < -1e-5 || l1 < -1e-5 || l2 < -1e-5) continue;
        l0 *= iw[0]; l1 *= iw[1]; l2 *= iw[2]; double d = 1 / (l0 + l1 + l2); int64_t i = (int64_t)y * W + x;
        float far = (float)(flat ? l0 * p[0].c[2] + l1 * p[1].c[2] + l2 * p[2].c[2] : d);     // without perspective w says nothing about distance
        if (far < z[i] || (far == z[i] && id < ib[i])) { z[i] = far; ib[i] = id; ub[i] = (l0 * p[0].b[0] + l1 * p[1].b[0] + l2 * p[2].b[0]) * d; vb[i] = (l0 * p[0].b[1] + l1 * p[1].b[1] + l2 * p[2].b[1]) * d; }
        }
    }
}
typedef struct {
    int W, H, y0, y1, n;                    // rows y0..y1; n spots per pixel, or 0 for one in the middle of every pixel
    const int32_t *rank; const float *spot; // with spots: number of the pixel in the list or -1, and places inside a pixel
    float *z, *ub, *vb; int64_t *ib;
} Grid;
static void draw(const V *p, int64_t id, int flat, const Grid *g) {
    if (!g->n) { one(p, id, flat, g->W, g->H, g->z, g->ib, g->ub, g->vb); return; }
    double iw[3], sx[3], sy[3];
    for (int k = 0; k < 3; k++) { iw[k] = 1 / p[k].c[3]; sx[k] = (p[k].c[0] * iw[k] * .5 + .5) * g->W - .5; sy[k] = (.5 - p[k].c[1] * iw[k] * .5) * g->H - .5; }
    double mx = fmin(sx[0], fmin(sx[1], sx[2])), Mx = fmax(sx[0], fmax(sx[1], sx[2])), my = fmin(sy[0], fmin(sy[1], sy[2])), My = fmax(sy[0], fmax(sy[1], sy[2]));
    int x0 = (int)ceil(fmax(mx - 2, 0)), x1 = (int)floor(fmin(Mx + 2, g->W - 1)), y0 = (int)ceil(fmax(my - 2, g->y0)), y1 = (int)floor(fmin(My + 2, g->y1 - 1));
    double A = (sx[1] - sx[0]) * (sy[2] - sy[0]) - (sx[2] - sx[0]) * (sy[1] - sy[0]); if (x1 < x0 || y1 < y0 || fabs(A) < 1e-12) return;
    double r = 1 / A, ax = (sy[2] - sy[0]) * r, ay = -(sx[2] - sx[0]) * r, bx = -(sy[1] - sy[0]) * r, by = (sx[1] - sx[0]) * r;
    for (int y = y0; y <= y1; y++) {
        int a, b; if (!ends(A, sx, sy, y - 2., y + 2., x0, x1, 2, &a, &b)) continue;
        for (int x = a; x <= b; x++) {
        int64_t k = g->rank[(int64_t)y * g->W + x]; if (k < 0) continue;
        for (int s = 0; s < g->n; s++) {
            double dx = x + g->spot[2 * s] - sx[0], dy = y + g->spot[2 * s + 1] - sy[0], l1 = dx * ax + dy * ay, l2 = dx * bx + dy * by, l0 = 1 - l1 - l2;
            if (l0 < -1e-5 || l1 < -1e-5 || l2 < -1e-5) continue;
            l0 *= iw[0]; l1 *= iw[1]; l2 *= iw[2]; double d = 1 / (l0 + l1 + l2); int64_t i = k * g->n + s;
            float far = (float)(flat ? l0 * p[0].c[2] + l1 * p[1].c[2] + l2 * p[2].c[2] : d);
            if (far < g->z[i]) { g->z[i] = far; g->ib[i] = id; g->ub[i] = (l0 * p[0].b[0] + l1 * p[1].b[0] + l2 * p[2].b[0]) * d; g->vb[i] = (l0 * p[0].b[1] + l1 * p[1].b[1] + l2 * p[2].b[1]) * d; }
        }
        }
    }
}
static void some(const float *tri, int64_t t0, int64_t t1, const float *M, const Grid *g_) {
    int flat = M[12] == 0 && M[13] == 0 && M[14] == 0;
    for (int64_t t = t0; t < t1; t++) {
        V p[3]; int l = 1, R = 1, u = 1, o = 1, f = 1, in = 0; double d[3];
        for (int k = 0; k < 3; k++) {
            const float *q = tri + t * 9 + k * 3; double *c = p[k].c;
            for (int j = 0; j < 4; j++) c[j] = (double)M[j * 4] * q[0] + (double)M[j * 4 + 1] * q[1] + (double)M[j * 4 + 2] * q[2] + M[j * 4 + 3];
            for (int j = 0; j < 3; j++) p[k].b[j] = j == k;
            l &= c[0] < -c[3]; R &= c[0] > c[3]; u &= c[1] < -c[3]; o &= c[1] > c[3]; f &= c[2] > c[3]; d[k] = c[2] + c[3]; in += d[k] > 0;
        }
        if (l | R | u | o | f || !in) continue;
        if (in == 3) { draw(p, t, flat, g_); continue; }
        V g[4]; int m = 0;
        for (int k = 0; k < 3; k++) {
            int j = (k + 1) % 3; if (d[k] > 0) g[m++] = p[k];
            if ((d[k] > 0) != (d[j] > 0)) { double s = d[k] / (d[k] - d[j]); for (int e = 0; e < 4; e++) g[m].c[e] = p[k].c[e] + s * (p[j].c[e] - p[k].c[e]); for (int e = 0; e < 3; e++) g[m].b[e] = p[k].b[e] + s * (p[j].b[e] - p[k].b[e]); m++; }
        }
        for (int k = 1; k + 1 < m; k++) { V h[3] = {g[0], g[k], g[k + 1]}; draw(h, t, flat, g_); }
    }
}
// Triangles t0..t1 on top of what the buffers hold already. Every thread has its own buffers, join() puts them together;
// of two triangles at the same distance the first one wins, so the order of the work makes no difference.
API void part(const float *tri, int64_t t0, int64_t t1, const float *M, int W, int H, float *z, int64_t *ib, float *ub, float *vb) {
    Grid g = {.W = W, .H = H, .y1 = H, .z = z, .ib = ib, .ub = ub, .vb = vb};
    some(tri, t0, t1, M, &g);
}
API void join(int64_t from, int64_t to, const float *z2, const int64_t *i2, const float *u2, const float *v2, float *z, int64_t *ib, float *ub, float *vb) {
    for (int64_t i = from; i < to; i++) if (i2[i] >= 0 && (z2[i] < z[i] || (z2[i] == z[i] && i2[i] < ib[i]))) { z[i] = z2[i]; ib[i] = i2[i]; ub[i] = u2[i]; vb[i] = v2[i]; }
}

// World-space corners t0..t1 of a mesh: m is 3x4
API void soup(const float *co, const int32_t *ix, int64_t t0, int64_t t1, const float *m, float *out) {
    for (int64_t t = t0 * 3; t < t1 * 3; t++) {
        const float *q = co + (int64_t)ix[t] * 3;
        for (int c = 0; c < 3; c++) out[t * 3 + c] = q[0] * m[c * 4] + q[1] * m[c * 4 + 1] + q[2] * m[c * 4 + 2] + m[c * 4 + 3];
    }
}

// Object, distance and normal behind the pixels of rows y0..y1
API void locate(const int64_t *id, const float *u, const float *v, const int32_t *owner, const float *tri, const float *row, int W, int y0, int y1,
                int32_t *obj, float *w, float *nor) {
    for (int64_t i = (int64_t)y0 * W; i < (int64_t)y1 * W; i++) {
        float *n = nor + i * 3;
        if (id[i] < 0) { obj[i] = -1; w[i] = INFINITY; n[0] = n[1] = n[2] = 0; continue; }
        const float *q = tri + id[i] * 9; float a = u[i], b = v[i], e = 1 - a - b, d = row[3], s[3], t[3];
        obj[i] = owner[id[i]];
        for (int c = 0; c < 3; c++) { d += (a * q[c] + b * q[3 + c] + e * q[6 + c]) * row[c]; s[c] = q[3 + c] - q[c]; t[c] = q[6 + c] - q[c]; }
        w[i] = d;
        n[0] = s[1] * t[2] - s[2] * t[1]; n[1] = s[2] * t[0] - s[0] * t[2]; n[2] = s[0] * t[1] - s[1] * t[0];
        float l = 1 / (sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) + 1e-30f);
        for (int c = 0; c < 3; c++) n[c] *= l;
    }
}

// Pixels on an outline, rows y0..y1: two objects mix there, or two layers or sides of one object
static int apart(const int32_t *obj, const float *w, const float *n, int64_t a, int64_t b) {
    return obj[a] != obj[b] || fabsf(w[a] - w[b]) > .05f * fabsf(w[a]) || (obj[a] >= 0 && n[a * 3] * n[b * 3] + n[a * 3 + 1] * n[b * 3 + 1] + n[a * 3 + 2] * n[b * 3 + 2] < .8f);
}
API void outline(const int32_t *obj, const float *w, const float *n, int W, int H, int y0, int y1, uint8_t *mix) {
    for (int y = y0; y < y1; y++) for (int x = 0; x < W; x++) {
        int64_t i = (int64_t)y * W + x;
        mix[i] = (y > 0 && apart(obj, w, n, i, i - W)) || (y + 1 < H && apart(obj, w, n, i + W, i)) || (x > 0 && apart(obj, w, n, i, i - 1)) || (x + 1 < W && apart(obj, w, n, i + 1, i));
    }
}

// The same for several spots inside some of the pixels, in rows y0..y1. z must come filled with INFINITY, ib with -1.
API void spots(const float *tri, int64_t n, const float *M, int W, int H, int y0, int y1, const int32_t *rank, const float *spot, int count,
               float *z, int64_t *ib, float *ub, float *vb) {
    Grid g = {W, H, y0, y1, count, rank, spot, z, ub, vb, ib};
    some(tri, 0, n, M, &g);
}

// See tone() in framethrift.py
API void tone(const float *c, int64_t n, int C, float gain, float top, float *out) {
    for (int64_t k = 0; k < n; k++) for (int j = 0; j < 3; j++) {
        float x = c[k * C + j] * gain;
        x = x > 0 ? x < top ? x : top : 0;
        out[k * 3 + j] = x > 1 ? 1 + .5f * logf(x) : sqrtf(x);
    }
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

// Where was the surface point behind each pixel in a key frame, and did the key frame see it? Rows y0..y1.
// id, u, v, obj: visibility buffer of the frame; shift, want: per object, triangle offset and object number in the key frame
// (want -2: not there). ray: 3x4, direction of the background for a homogeneous screen point.
API void pull(const int64_t *id, const float *u, const float *v, const int32_t *obj, const int64_t *shift, const int32_t *want,
              const float *tri, const double *M, const double *row, const double *ray, const int32_t *kobj, const float *kw,
              const float *img, int W, int H, int C, int y0, int y1, float *out, uint8_t *ok) {
    for (int Y = y0; Y < y1; Y++) for (int X = 0; X < W; X++) {
        int64_t i = (int64_t)Y * W + X, t = id[i];
        int hit = t >= 0, w = hit ? want[obj[i]] : -1;
        double x = 0, y = 0, d = 0, h;
        ok[i] = 0;
        if (w == -2) { for (int c = 0; c < C; c++) out[i * C + c] = img[i * C + c]; continue; }
        if (hit) {
            const float *q = tri + (t + shift[obj[i]]) * 9;
            double a = u[i], b = v[i], e = 1 - a - b, p[3];
            for (int c = 0; c < 3; c++) p[c] = a * q[c] + b * q[3 + c] + e * q[6 + c];
            x = M[0] * p[0] + M[1] * p[1] + M[2] * p[2] + M[3]; y = M[4] * p[0] + M[5] * p[1] + M[6] * p[2] + M[7];
            h = M[12] * p[0] + M[13] * p[1] + M[14] * p[2] + M[15]; d = row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
        } else {
            double sx = (X + .5) / W * 2 - 1, sy = 1 - (Y + .5) / H * 2, p[3];
            for (int c = 0; c < 3; c++) p[c] = ray[c * 4] * sx + ray[c * 4 + 1] * sy + ray[c * 4 + 2];
            x = M[0] * p[0] + M[1] * p[1] + M[2] * p[2]; y = M[4] * p[0] + M[5] * p[1] + M[6] * p[2];
            h = d = M[12] * p[0] + M[13] * p[1] + M[14] * p[2];
            if (M[12] == 0 && M[13] == 0 && M[14] == 0) { x = sx; y = sy; h = d = 1; }      // without perspective the sky is one colour
        }
        if (fabs(h) < 1e-9) h = 1e-9;
        x = (x / h * .5 + .5) * W - .5; y = (.5 - y / h * .5) * H - .5;
        int in = h > 0 && x > -.5 && x < W - .5 && y > -.5 && y < H - .5;
        float px = (float)(x > -1 ? x < W ? x : W : -1), py = (float)(y > -1 ? y < H ? y : H : -1);
        if (in) {
            int a = (int)floorf(px), b = (int)floorf(py), near = 0;
            for (int k = 0; k < 4 && !near; k++) {                  // any of the four will do: silhouettes are one pixel wide
                int xx = a + (k & 1), yy = b + (k >> 1);
                xx = xx < 0 ? 0 : xx >= W ? W - 1 : xx; yy = yy < 0 ? 0 : yy >= H ? H - 1 : yy;
                int64_t n = (int64_t)yy * W + xx;
                near = kobj[n] == w && (!hit || fabs(kw[n] - d) < .015 * fabs(d));
            }
            ok[i] = near;
        }
        sample(img, W, H, C, &px, &py, 1, out + i * C);
    }
}

// Colour of single surface points in a key frame, for pixels on an outline. There the key frame shows a mix of two
// objects, so the colour comes from the nearest pixels that show nothing but the wanted object (mix: 0 there).
// px: pixels to do; id, u, v: visibility for one spot inside each of them, step apart; owner: object per triangle; the rest as in pull.
API void rim(const int64_t *px, int64_t n, int step, const int64_t *id, const float *u, const float *v, const int32_t *owner, const int64_t *shift,
             const int32_t *want, const float *tri, const double *M, const double *row, const double *ray, const int32_t *kobj, const float *kw,
             const float *knor, const uint8_t *mix, const float *img, int W, int H, int C, float *out, uint8_t *ok) {
    int flat = M[12] == 0 && M[13] == 0 && M[14] == 0;
    for (int64_t k = 0; k < n; k++) {
        int64_t i = px[k], m = k * step, t = id[m];
        int hit = t >= 0, o = hit ? owner[t] : -1, w = hit ? want[o] : -1;
        double x, y, d, h, N[3] = {0, 0, 0};
        ok[k] = 0;
        for (int c = 0; c < C; c++) out[k * C + c] = 0;
        if (w == -2) continue;
        if (hit) {
            const float *q = tri + (t + shift[o]) * 9;
            double a = u[m], b = v[m], e = 1 - a - b, p[3];
            for (int c = 0; c < 3; c++) p[c] = a * q[c] + b * q[3 + c] + e * q[6 + c];
            double g[3] = {q[3] - q[0], q[4] - q[1], q[5] - q[2]}, f[3] = {q[6] - q[0], q[7] - q[1], q[8] - q[2]}, L;
            for (int c = 0; c < 3; c++) N[c] = g[(c + 1) % 3] * f[(c + 2) % 3] - g[(c + 2) % 3] * f[(c + 1) % 3];
            L = sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]) + 1e-30;
            for (int c = 0; c < 3; c++) N[c] /= L;
            x = M[0] * p[0] + M[1] * p[1] + M[2] * p[2] + M[3]; y = M[4] * p[0] + M[5] * p[1] + M[6] * p[2] + M[7];
            h = M[12] * p[0] + M[13] * p[1] + M[14] * p[2] + M[15]; d = row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
        } else {
            double sx = (i % W + .5) / W * 2 - 1, sy = 1 - (i / W + .5) / H * 2, p[3];
            for (int c = 0; c < 3; c++) p[c] = ray[c * 4] * sx + ray[c * 4 + 1] * sy + ray[c * 4 + 2];
            x = M[0] * p[0] + M[1] * p[1] + M[2] * p[2]; y = M[4] * p[0] + M[5] * p[1] + M[6] * p[2];
            h = d = M[12] * p[0] + M[13] * p[1] + M[14] * p[2];
            if (flat) { x = sx; y = sy; h = d = 1; }
        }
        if (h < 1e-9) continue;
        x = (x / h * .5 + .5) * W - .5; y = (.5 - y / h * .5) * H - .5;
        if (!(x > -1 && x < W && y > -1 && y < H)) continue;
        int cx = (int)floor(x + .5), cy = (int)floor(y + .5);
        float sum = 0;
        for (int yy = cy - 2; yy <= cy + 2; yy++) for (int xx = cx - 2; xx <= cx + 2; xx++) {
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) continue;
            int64_t q = (int64_t)yy * W + xx;
            if (kobj[q] != w || mix[q] || (hit && (fabs(kw[q] - d) > .03 * fabs(d) || knor[q * 3] * N[0] + knor[q * 3 + 1] * N[1] + knor[q * 3 + 2] * N[2] < .8))) continue;
            double r = (xx - x) * (xx - x) + (yy - y) * (yy - y);
            float g = (float)exp(-r * 1.5) + 1e-6f;
            for (int c = 0; c < C; c++) out[k * C + c] += g * img[q * C + c];
            sum += g;
        }
        if (sum > 0) { ok[k] = 1; for (int c = 0; c < C; c++) out[k * C + c] /= sum; }
    }
}
