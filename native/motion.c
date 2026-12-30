// SPDX-License-Identifier: GPL-2.0-or-later
// One moment of an open shutter: what is visible right now, and which colour the two key frames have for it.
#include "core.c"
typedef struct { const float *img, *w, *M, *far, *tri; const int64_t *map; const int32_t *obj, *want; } Key;

static float dotrow(const float *m, float x, float y, float z, float w) { return m[0] * x + m[1] * y + m[2] * z + m[3] * w; }

// What each pixel sees at one moment. a, b: triangles at the two motion steps around it, s: position between them.
API void moment(const float *a, const float *b, float s, int64_t n, const float *M, int W, int H, int64_t *id, float *u, float *v) {
    float *tri = malloc(sizeof(float) * 9 * (n ? n : 1));
    for (int64_t i = 0; i < n * 9; i++) tri[i] = a[i] + s * (b[i] - a[i]);
    float *z = malloc(sizeof(float) * W * H);
    for (int64_t i = 0; i < (int64_t)W * H; i++) { z[i] = INFINITY; id[i] = -1; u[i] = v[i] = 0; }
    part(tri, 0, n, M, W, H, z, id, u, v);
    free(z);
    free(tri);
}

// Adds one moment to the rows y0 <= y < y1 of acc. I: clip to world.
// acc, per pixel: sum of [key 0 where both know it, key 1 where both know it, only key 0, only key 1, nobody] (C each),
// then how much of the shutter time fell into [both, only 0, only 1, nobody].
API void expose(const int64_t *id, const float *u, const float *v, const int32_t *owner, const double *I,
                int W, int H, int C, int y0_, int y1_, float share, float t, const Key *key, float *acc) {
    int S = 5 * C + 4;
    for (int y = y0_; y < y1_; y++) for (int x = 0; x < W; x++) {
        int64_t p = (int64_t)y * W + x, i = id[p];
        float c[2][8], d[3] = {0, 0, 0}, l[3] = {u[p], v[p], 1 - u[p] - v[p]}, *q = acc + p * S; int ok[2];
        if (i < 0) {                                     // background: only the direction matters
            double e[2][4], nx = (x + .5) / W * 2 - 1, ny = 1 - (y + .5) / H * 2;
            for (int k = 0; k < 2; k++) for (int j = 0; j < 4; j++) e[k][j] = I[j * 4] * nx + I[j * 4 + 1] * ny + I[j * 4 + 2] * (k ? .5 : -1) + I[j * 4 + 3];
            for (int j = 0; j < 3; j++) d[j] = (float)(e[1][j] / e[1][3] - e[0][j] / e[0][3]);
        }
        for (int k = 0; k < 2; k++) {
            const Key *K = key + k; int64_t j = i < 0 ? -1 : K->map[i]; float P[3], h = i < 0 ? 0 : 1;
            const float *T = K->tri + (j < 0 ? 0 : j) * 9;
            for (int e = 0; e < 3; e++) P[e] = i < 0 ? d[e] : l[0] * T[e] + l[1] * T[3 + e] + l[2] * T[6 + e];
            float w = dotrow(K->M + 12, P[0], P[1], P[2], h), r = 1 / (fabsf(w) < 1e-9f ? 1e-9f : w);
            float px = (dotrow(K->M, P[0], P[1], P[2], h) * r * .5f + .5f) * W - .5f, py = (.5f - dotrow(K->M + 4, P[0], P[1], P[2], h) * r * .5f) * H - .5f;
            ok[k] = (i < 0 || j >= 0) && w > 0 && px > -.5f && px < W - .5f && py > -.5f && py < H - .5f;
            if (!(px > -1)) px = -1; if (!(px < W)) px = W; if (!(py > -1)) py = -1; if (!(py < H)) py = H;
            if (ok[k]) {                                 // 0: the key frame did not see this surface there, 1: right at an edge, 2: clearly
                float D = i < 0 ? 0 : dotrow(K->far, P[0], P[1], P[2], 1);
                int32_t want = i < 0 ? -1 : K->want[owner[i]]; int seen = 0, clear = 1, x0 = (int)floorf(px), y0 = (int)floorf(py);
                for (int g = 0; g < 16; g++) {
                    int xx = x0 - 1 + (g & 3), yy = y0 - 1 + (g >> 2), inner = xx >= x0 && xx <= x0 + 1 && yy >= y0 && yy <= y0 + 1;
                    if (!inner && (fabsf(xx - px) > 1.4f || fabsf(yy - py) > 1.4f)) continue;
                    xx = xx < 0 ? 0 : xx >= W ? W - 1 : xx; yy = yy < 0 ? 0 : yy >= H ? H - 1 : yy;
                    int64_t o = (int64_t)yy * W + xx; int same = K->obj[o] == want; float gap = i < 0 ? 0 : fabsf(K->w[o] - D);
                    if (inner) seen |= same && !(gap >= .015f * D);
                    // an outline is a mix of two surfaces: fine if the same two meet here too, a ghost if not
                    if (clear && K->obj[o] != want) {
                        int meets = 0;
                        for (int e = 0; e < 9 && !meets; e++) {
                            int ax = x + e % 3 - 1, ay = y + e / 3 - 1; if (ax < 0 || ay < 0 || ax >= W || ay >= H) continue;
                            int64_t near = id[(int64_t)ay * W + ax]; meets = (near < 0 ? -1 : K->want[owner[near]]) == K->obj[o];
                        }
                        clear = meets;
                    }
                }
                ok[k] = seen * (1 + clear);
            }
            sample(K->img, W, H, C, &px, &py, 1, c[k]);
        }
        // edges carry a trace of what was in front of or behind them: a key frame with a clear view goes first
        if (ok[0] + ok[1] == 3) { ok[0] &= 2; ok[1] &= 2; }
        if (ok[0] && ok[1]) { for (int e = 0; e < C; e++) { q[e] += share * c[0][e]; q[C + e] += share * c[1][e]; } q[5 * C] += share; }
        else if (ok[0]) { for (int e = 0; e < C; e++) q[2 * C + e] += share * c[0][e]; q[5 * C + 1] += share; }
        else if (ok[1]) { for (int e = 0; e < C; e++) q[3 * C + e] += share * c[1][e]; q[5 * C + 2] += share; }
        else { for (int e = 0; e < C; e++) q[4 * C + e] += share * (c[0][e] * (1 - t) + c[1][e] * t); q[5 * C + 3] += share; }
    }
}
