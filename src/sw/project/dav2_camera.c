/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Driver for student_hdmi. See dav2_camera.h.
 */

#include <stdio.h>
#include <stdint.h>

#include "dav2_camera.h"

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
