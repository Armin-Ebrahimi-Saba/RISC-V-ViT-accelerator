/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Driver for student_hdmi. See dav2_camera.h.
 */

#include <stdio.h>
#include <stdint.h>

#include "dav2_camera.h"
#include "dav2.h"

#define HDMI_BASE    0x20020000u
#define HDMI_CTRL    (HDMI_BASE + 0x0000u)
#define HDMI_STATUS  (HDMI_BASE + 0x0004u)
#define HDMI_RES     (HDMI_BASE + 0x0008u)
#define HDMI_LANES   (HDMI_BASE + 0x000Cu)
#define HDMI_GEOM    (HDMI_BASE + 0x0010u)
#define HDMI_DEPTH   (HDMI_BASE + 0x4000u)
#define HDMI_CAPTURE (HDMI_BASE + 0x10000u)

#define REG32(a) (*(volatile uint32_t *)(a))

/* 50 MHz cycle counter, as in main.c. */
static inline uint32_t cycles32(void)
{
    uint32_t c;
    __asm__ volatile("csrr %0, mcycle" : "=r"(c));
    return c;
}

/* ImageNet normalisation x = (p / 255 - mean) / std, as x = p * A + B in
 * Q16: A = 2^16 / (255 * std), B = -2^16 * mean / std. Order R, G, B. */
static const int32_t norm_a[3] = { 1122, 1147, 1142 };
static const int32_t norm_b[3] = { -138799, -133413, -118256 };

#define ACT_QMAX 8191

uint32_t cam_status(void)
{
    return REG32(HDMI_STATUS);
}

void cam_report(void)
{
    uint32_t st = REG32(HDMI_STATUS), res = REG32(HDMI_RES);
    uint32_t ln = REG32(HDMI_LANES);
    printf("hdmi: status %lx (done %lu, lanes locked %lu, mmcm %lu, idelay %lu), "
           "input %lu x %lu\n",
           (unsigned long)st, (unsigned long)(st & 1u), (unsigned long)((st >> 1) & 1u),
           (unsigned long)((st >> 2) & 1u), (unsigned long)((st >> 3) & 1u),
           (unsigned long)(res & 0xFFFFu), (unsigned long)(res >> 16));
    for (int i = 0; i < 3; i++) {
        uint32_t l = ln >> (10 * i);
        printf("hdmi: lane %d locked %lu slip %lu tap %lu\n", i,
               (unsigned long)((l >> 9) & 1u), (unsigned long)((l >> 5) & 15u),
               (unsigned long)(l & 31u));
    }
}

/* IEEE 754 single for num / den, num > 0, den > 0, by integer arithmetic. */
static uint32_t f32_ratio(uint64_t num, uint64_t den)
{
    int e = 0;
    /* Bring the quotient into [2^23, 2^24) with 2^e as the scale. */
    while (num < (den << 23)) { num <<= 1; e--; }
    while (num >= (den << 24)) { den <<= 1; e++; }
    uint64_t q = (num + den / 2u) / den;
    if (q == (1ull << 24)) { q >>= 1; e++; }
    return ((uint32_t)(e + 23 + 127) << 23) | ((uint32_t)q & 0x7FFFFFu);
}

int cam_grab(int16_t *hwc, uint32_t *scale_bits, int n, unsigned timeout_ms)
{
    if ((REG32(HDMI_GEOM) & 0xFFFFu) != (uint32_t)n) {
        printf("hdmi: capture size %lu, model input %d\n",
               (unsigned long)(REG32(HDMI_GEOM) & 0xFFFFu), n);
        return -1;
    }
    if (!(REG32(HDMI_STATUS) & 2u))
        return -1;

    /* CTRL bits 1 and 2 keep their values. */
    REG32(HDMI_CTRL) = (REG32(HDMI_CTRL) & 6u) | 1u;
    uint32_t t0 = cycles32();
    while (!(REG32(HDMI_STATUS) & 1u)) {
        if ((cycles32() - t0) / 50000u > timeout_ms)
            return -1;
    }

    /* Two passes over the capture RAM: the first finds the largest
     * magnitude, the second quantises against it. */
    const int np = n * n;
    int32_t amax = 1;
    for (int i = 0; i < np; i++) {
        uint32_t w = REG32(HDMI_CAPTURE + 4u * (uint32_t)i);
        for (int c = 0; c < 3; c++) {
            int32_t p = (int32_t)((w >> (16 - 8 * c)) & 0xFFu);
            int32_t x = p * norm_a[c] + norm_b[c];
            if (x < 0) x = -x;
            if (x > amax) amax = x;
        }
    }
    const int32_t half = amax / 2;
    for (int i = 0; i < np; i++) {
        uint32_t w = REG32(HDMI_CAPTURE + 4u * (uint32_t)i);
        for (int c = 0; c < 3; c++) {
            int32_t p = (int32_t)((w >> (16 - 8 * c)) & 0xFFu);
            int32_t x = (p * norm_a[c] + norm_b[c]) * ACT_QMAX;
            int32_t q = (x >= 0) ? (x + half) / amax : -((-x + half) / amax);
            hwc[3 * i + c] = (int16_t)q;
        }
    }
    /* real = q * scale, scale = amax / 2^16 / ACT_QMAX */
    *scale_bits = f32_ratio((uint64_t)amax, (uint64_t)ACT_QMAX << 16);
    return 0;
}

void cam_show(const int16_t *depth_q, int n)
{
    const int np = n * n;
    int32_t lo = depth_q[0], hi = depth_q[0];
    for (int i = 1; i < np; i++) {
        if (depth_q[i] < lo) lo = depth_q[i];
        if (depth_q[i] > hi) hi = depth_q[i];
    }
    int32_t span = hi - lo;
    if (span < 1) span = 1;
    for (int i = 0; i < np; i += 4) {
        uint32_t w = 0;
        for (int k = 0; k < 4 && i + k < np; k++) {
            uint32_t v = (uint32_t)(((depth_q[i + k] - lo) * 255 + span / 2) / span);
            w |= v << (8 * k);
        }
        REG32(HDMI_DEPTH + (uint32_t)i) = w;
    }
}

/* ------------------------------------------------- face detection (YuNet) */

int cam_grab_bgr(int16_t *hwc, uint32_t *scale_bits, int size, unsigned timeout_ms)
{
    const int n = (int)(REG32(HDMI_GEOM) & 0xFFFFu);
    if (n > size) {
        printf("hdmi: capture size %d, model input %d\n", n, size);
        return -1;
    }
    if (!(REG32(HDMI_STATUS) & 2u))
        return -1;
    REG32(HDMI_CTRL) = (REG32(HDMI_CTRL) & 6u) | 1u;
    uint32_t t0 = cycles32();
    while (!(REG32(HDMI_STATUS) & 1u)) {
        if ((cycles32() - t0) / 50000u > timeout_ms)
            return -1;
    }
    /* the n x n picture at the top left, zeros right and below; channels
     * B, G, R as OpenCV gives them; q = 32 p, so the scale is 1/32 */
    for (int y = 0; y < size; y++)
        for (int x = 0; x < size; x++) {
            int16_t *o = hwc + 3 * (y * size + x);
            if (y >= n || x >= n) {
                o[0] = o[1] = o[2] = 0;
                continue;
            }
            const uint32_t w = REG32(HDMI_CAPTURE + 4u * (uint32_t)(y * n + x));
            o[0] = (int16_t)((w & 0xFFu) << 5);           /* B */
            o[1] = (int16_t)(((w >> 8) & 0xFFu) << 5);    /* G */
            o[2] = (int16_t)(((w >> 16) & 0xFFu) << 5);   /* R */
        }
    *scale_bits = 0x3D000000u;                            /* 1/32 */
    return 0;
}

/* e^x for |x| < 20, by 2^(x log2 e): integer part as an exponent, the
 * fraction by a polynomial (relative error below 1e-6) */
static float cam_expf(float x)
{
    float t = x * 1.4426950409f;
    int k = (int)(t < 0.0f ? t - 1.0f : t);
    float f = (t - (float)k) * 0.6931471806f;            /* in [0, ln 2) */
    float p = 1.0f + f * (1.0f + f * (0.5f + f * (0.16666667f
              + f * (0.041666668f + f * (0.008333334f + f * 0.0013888889f)))));
    for (; k > 0; k--) p *= 2.0f;
    for (; k < 0; k++) p *= 0.5f;
    return p;
}

typedef struct { float x, y, w, h, s, lm[10]; } cam_face_t;

static float cam_iou(const cam_face_t *a, const cam_face_t *b)
{
    float x0 = a->x > b->x ? a->x : b->x, y0 = a->y > b->y ? a->y : b->y;
    float x1 = a->x + a->w < b->x + b->w ? a->x + a->w : b->x + b->w;
    float y1 = a->y + a->h < b->y + b->h ? a->y + a->h : b->y + b->h;
    if (x1 <= x0 || y1 <= y0) return 0.0f;
    const float i = (x1 - x0) * (y1 - y0);
    return i / (a->w * a->h + b->w * b->h - i);
}

static void cam_dot(uint8_t *img, int n, int x, int y)
{
    if (x >= 0 && x < n && y >= 0 && y < n) img[y * n + x] = 255;
}

int cam_show_faces(const int16_t *out_q, int32_t scale_m, int32_t scale_sh, int size,
                   int score_pct)
{
    enum { MAXC = 64 };
    /* BRAM is short: the picture and the candidates use the engine's
     * scratch buffer, which is free between frames */
    uint8_t *img = (uint8_t *)dav2_scratch;
    cam_face_t *cand = (cam_face_t *)(img + 128 * 128);
    const int n = (int)(REG32(HDMI_GEOM) & 0xFFFFu);
    if (n > 128 || 128 * 128 + MAXC * sizeof(cam_face_t) > sizeof dav2_scratch)
        return -1;
    /* the output's real scale m 2^-sh as a float */
    float sc = (float)scale_m;
    for (int i = 0; i < scale_sh; i++) sc *= 0.5f;
    for (int i = 0; i > scale_sh; i--) sc *= 2.0f;
    const float thr = (float)score_pct / 100.0f, thr2 = thr * thr;

    /* the joined output: cls, obj, bbox, kps, each for strides 8, 16, 32 */
    static const int strides[3] = { 8, 16, 32 };
    int na[3], total = 0;
    for (int s = 0; s < 3; s++) { na[s] = (size / strides[s]) * (size / strides[s]); total += na[s]; }
    const int16_t *cls = out_q, *obj = cls + total, *box = obj + total, *kps = box + 4 * total;
    int nc = 0, base = 0;
    for (int s = 0; s < 3; s++) {
        const int st = strides[s], cols = size / st;
        for (int i = 0; i < na[s] && nc < MAXC; i++) {
            const int a = base + i;
            float c = cls[a] * sc, o = obj[a] * sc;
            c = c < 0.0f ? 0.0f : c > 1.0f ? 1.0f : c;
            o = o < 0.0f ? 0.0f : o > 1.0f ? 1.0f : o;
            if (c * o < thr2)
                continue;
            const int r = i / cols, cc = i % cols;
            cam_face_t *f = &cand[nc++];
            const float cx = (cc + box[4 * a] * sc) * st, cy = (r + box[4 * a + 1] * sc) * st;
            f->w = cam_expf(box[4 * a + 2] * sc) * st;
            f->h = cam_expf(box[4 * a + 3] * sc) * st;
            f->x = cx - f->w / 2.0f;
            f->y = cy - f->h / 2.0f;
            f->s = c * o;
            for (int j = 0; j < 5; j++) {
                f->lm[2 * j] = (kps[10 * a + 2 * j] * sc + cc) * st;
                f->lm[2 * j + 1] = (kps[10 * a + 2 * j + 1] * sc + r) * st;
            }
        }
        base += na[s];
    }
    /* non-maximum suppression, IoU 0.3, highest score first */
    for (int i = 0; i < nc; i++)
        for (int j = i + 1; j < nc; j++)
            if (cand[j].s > cand[i].s) { cam_face_t t = cand[i]; cand[i] = cand[j]; cand[j] = t; }
    int nf = 0;
    for (int i = 0; i < nc; i++) {
        int keep = 1;
        for (int j = 0; j < nf && keep; j++)
            if (cam_iou(&cand[i], &cand[j]) > 0.3f) keep = 0;
        if (keep) cand[nf++] = cand[i];
    }

    /* the picture: luma, dimmed to 0..200, then the boxes and landmarks at
     * 255 (the colour map's brightest colour) */
    for (int i = 0; i < n * n; i++) {
        const uint32_t w = REG32(HDMI_CAPTURE + 4u * (uint32_t)i);
        const uint32_t y = (77u * ((w >> 16) & 0xFFu) + 150u * ((w >> 8) & 0xFFu)
                            + 29u * (w & 0xFFu)) >> 8;
        img[i] = (uint8_t)(y * 200u / 255u);
    }
    for (int k = 0; k < nf; k++) {
        const cam_face_t *f = &cand[k];
        const int x0 = (int)f->x, y0 = (int)f->y;
        const int x1 = (int)(f->x + f->w), y1 = (int)(f->y + f->h);
        for (int x = x0; x <= x1; x++) { cam_dot(img, n, x, y0); cam_dot(img, n, x, y1); }
        for (int y = y0; y <= y1; y++) { cam_dot(img, n, x0, y); cam_dot(img, n, x1, y); }
        for (int j = 0; j < 5; j++)
            cam_dot(img, n, (int)f->lm[2 * j], (int)f->lm[2 * j + 1]);
        printf("face %d: x %d y %d w %d h %d, score %d %%\n", k, x0, y0, x1 - x0, y1 - y0,
               (int)(f->s * 100.0f));
    }
    for (int i = 0; i < n * n; i += 4) {
        uint32_t w = 0;
        for (int k = 0; k < 4 && i + k < n * n; k++)
            w |= (uint32_t)img[i + k] << (8 * k);
        REG32(HDMI_DEPTH + (uint32_t)i) = w;
    }
    return nf;
}
