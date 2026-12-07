/* SPDX-License-Identifier: CC0-1.0
 * SPDX-FileCopyrightText: 2026 RVLab Student Project
 *
 * Driver for student_hdmi (src/rtl/student/student_hdmi.sv): HDMI camera in,
 * HDMI monitor out.
 *
 * The block samples a CAP_N x CAP_N picture from the centre of one camera
 * frame into the capture RAM. The monitor shows the live camera picture
 * inside that square only, and the depth RAM in the top right corner.
 * These functions move pictures between those RAMs and the engine's
 * formats.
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

/* Face detection (YuNet through the graph interpreter). cam_grab_bgr: the
 * CAP_N x CAP_N picture at the top left of a size x size input (size >=
 * CAP_N, zeros elsewhere), channels B, G, R, q = 32 p (scale 1/32), as
 * OpenCV gives the model its input. */
int cam_grab_bgr(int16_t *hwc, uint32_t *scale_bits, int size, unsigned timeout_ms);

/* Decodes YuNet's joined output (cls, obj, bbox, kps for strides 8, 16, 32;
 * real value = q m 2^-sh) as OpenCV's FaceDetectorYN does, keeps faces whose
 * score sqrt(cls obj) is at least score_pct %, suppresses overlaps (IoU
 * 0.3), and shows the captured picture with the boxes and landmarks on the
 * monitor's right panel. Returns the number of faces, -1 on a size error. */
int cam_show_faces(const int16_t *out_q, int32_t scale_m, int32_t scale_sh, int size,
                   int score_pct);

#endif
