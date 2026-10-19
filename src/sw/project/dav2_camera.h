/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Driver for student_hdmi (src/rtl/student/student_hdmi.sv): HDMI camera in,
 * HDMI monitor out.
 *
 * The block samples a CAP_N x CAP_N picture from the centre of one camera
 * frame into the capture RAM, and shows the depth RAM next to the live
 * camera picture on the monitor. These functions move pictures between
 * those RAMs and the engine's formats.
 */

#ifndef DAV2_CAMERA_H
#define DAV2_CAMERA_H

#include <stdint.h>

/* Status of the input, for printing. Returns the STATUS register:
 * bit 0 capture done, bit 1 lanes locked, bit 2 MMCM locked, bit 3
 * IDELAYCTRL ready. */
uint32_t cam_status(void);

/* Prints STATUS, the measured input size and each lane's tap and bitslip. */
void cam_report(void);

/* Captures one camera frame and converts it to the engine's input: n x n x 3
 * int16, HWC, ImageNet-normalised, quantised so that the largest magnitude
 * is 8191, and the float32 scale as its bit pattern (dav2_image.py does the
 * same in floating point). n must equal the block's CAP_N.
 * Returns 0, or -1 if the input is not locked or no frame arrives within
 * timeout_ms. */
int cam_grab(int16_t *hwc, uint32_t *scale_bits, int n, unsigned timeout_ms);

/* Shows an n x n depth map on the monitor. Each frame is stretched to the
 * full 0..255 range, so near (large values) is bright. */
void cam_show(const int16_t *depth_q, int n);

#endif
