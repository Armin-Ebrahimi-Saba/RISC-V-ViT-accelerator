// SPDX-License-Identifier: SHL-2.1
// SPDX-FileCopyrightText: 2024 RVLab Contributors
//
// Top of the student-owned logic. Everything the project adds to the SoC
// hangs off this module; the platform (CPU, crossbar, DDR3, debug module)
// instantiates it once and gives it three bus connections:
//
//   tl_device_peri_*   a slow register window for peripherals (the LEDs)
//   tl_device_fast_*   a 256 MB window at 0x2000_0000 for register blocks
//                      that need low latency (the DMA and GEMM controls)
//   tl_host_*          one master port into the crossbar, so student logic
//                      can read and write memory on its own
//
// TL-UL ("TileLink Uncached Lightweight") is the on-chip bus: a request
// channel A (address, opcode, data) and a response channel D, each with a
// valid/ready handshake. A "device" answers requests; a "host" issues them.
// This module is a device on two ports and a host on one.
//
// Two masters share the single host port -- the DMA engine and the GEMM
// accelerator -- merged by a standard tlul_socket_m1. The fast device window
// is split between their register blocks by address with a tlul_socket_1n.

module student (
  input logic clk_i,
  input logic rst_ni,

  input  top_pkg::userio_board2fpga_t userio_i,
  output top_pkg::userio_fpga2board_t userio_o,

  output logic irq_o,

  input  tlul_pkg::tl_h2d_t tl_device_peri_i,
  output tlul_pkg::tl_d2h_t tl_device_peri_o,
  input  tlul_pkg::tl_h2d_t tl_device_fast_i,
  output tlul_pkg::tl_d2h_t tl_device_fast_o,

  input  tlul_pkg::tl_d2h_t tl_host_i,
  output tlul_pkg::tl_h2d_t tl_host_o
);

  logic [7:0] led;
  logic       hdmi_rx_sda_oe, hdmi_rx_hpa, hdmi_rx_txen, hdmi_tx_clk;
  logic [2:0] hdmi_tx;
  assign userio_o = '{
    led:            led,
    hdmi_rx_sda_oe: hdmi_rx_sda_oe,
    hdmi_rx_hpa:    hdmi_rx_hpa,
    hdmi_rx_txen:   hdmi_rx_txen,
    hdmi_tx_clk:    hdmi_tx_clk,
    hdmi_tx:        hdmi_tx,
    default:        '0
  };

  assign irq_o         = '0;

  student_rlight rlight_i (
    .clk_i,
    .rst_ni,
    .tl_o (tl_device_peri_o),
    .tl_i (tl_device_peri_i),
    .led_o(led)
  );

  // The fast device window (0x2000_0000, 256 MB) is shared by two masters,
  // each of which also drives a host port:
  //
  //   0x2000_0000  student_dma
  //   0x2001_0000  student_gemm   (int8 GEMM accelerator, see student_gemm.sv)
  //   0x2002_0000  student_hdmi   (camera in, monitor out, 128 KB, see student_hdmi.sv)
  //
  // Requests are steered by address on the way down and merged by the
  // standard TL-UL sockets on the way up.

  tlul_pkg::tl_h2d_t fast_h2d [3];
  tlul_pkg::tl_d2h_t fast_d2h [3];
  logic [1:0]        fast_sel;

  always_comb begin
    unique case (tl_device_fast_i.a_address[27:16])
      12'h000: fast_sel = 2'd0;   // student_dma
      12'h001: fast_sel = 2'd1;   // student_gemm
      12'h002, 12'h003: fast_sel = 2'd2;   // student_hdmi
      default: fast_sel = 2'd3;   // out of range -> socket returns an error
    endcase
  end

  // The register adapters' back-pressure would otherwise reach the crossbar
  // (and from there the CPU's instruction fetch) combinationally through this
  // socket; post-PnR that path missed 20 ns by 77 ps. Registering the host
  // side of the socket cuts it, at the cost of one cycle each way on fast
  // window accesses -- which are register pokes, so the latency is irrelevant.
  tlul_socket_1n #(
    .N(3),
    .HReqPass(1'b0),
    .HRspPass(1'b0)
  ) fast_split_i (
    .clk_i,
    .rst_ni,
    .tl_h_i     (tl_device_fast_i),
    .tl_h_o     (tl_device_fast_o),
    .tl_d_o     (fast_h2d),
    .tl_d_i     (fast_d2h),
    .dev_select (fast_sel)
  );

  tlul_pkg::tl_h2d_t host_h2d [2];
  tlul_pkg::tl_d2h_t host_d2h [2];

  tlul_socket_m1 #(
    .M(2)
  ) host_merge_i (
    .clk_i,
    .rst_ni,
    .tl_h_i (host_h2d),
    .tl_h_o (host_d2h),
    .tl_d_o (tl_host_o),
    .tl_d_i (tl_host_i)
  );

  student_dma dma_i (
    .clk_i,
    .rst_ni,
    .tl_o      (fast_d2h[0]),
    .tl_i      (fast_h2d[0]),
    .tl_host_o (host_h2d[0]),
    .tl_host_i (host_d2h[0])
  );

  // NROWS(128): 128 activation rows per tile, 128 multipliers. The weight
  // matrix streams from DDR3 once per tile, so the encoder's 82 tokens take
  // one pass over every weight matrix (two at 64 rows, six at 16), and the
  // DPT head's 15876-row convolutions 125 passes. Costs 128 block RAMs and
  // 128 DSPs of the chip's 365 and 740.
  //
  // MAX_INFLIGHT(8): eight reads in flight. The rvlab DDR3 cache pulses its
  // response for a single cycle regardless of d_ready, so a master with more
  // than one request outstanding can lose one; this used to force 1, at
  // 8.3 cycles per beat of pure latency. The block now remembers every
  // outstanding read's address in its reorder slot and re-issues the head
  // request when it stays unanswered, so a lost response costs RETRY_CYCLES
  // rather than the result. The retry counter (dbg4[31:16]) says how often
  // that happens on the board.
  student_gemm #(
    .NROWS       (128),
    .MAX_INFLIGHT(8)
  ) gemm_i (
    .clk_i,
    .rst_ni,
    .tl_o      (fast_d2h[1]),
    .tl_i      (fast_h2d[1]),
    .tl_host_o (host_h2d[1]),
    .tl_host_i (host_d2h[1])
  );

  // HDMI camera input and monitor output. The TMDS pins are buffered in
  // rvlab_fpga_top; this module gets the single-ended signals.
  student_hdmi hdmi_i (
    .clk_i,
    .rst_ni,
    .tl_i        (fast_h2d[2]),
    .tl_o        (fast_d2h[2]),
    .rx_clk_i    (userio_i.hdmi_rx_clk),
    .rx_i        (userio_i.hdmi_rx),
    .rx_scl_i    (userio_i.hdmi_rx_scl),
    .rx_sda_i    (userio_i.hdmi_rx_sda),
    .rx_sda_oe_o (hdmi_rx_sda_oe),
    .rx_hpa_o    (hdmi_rx_hpa),
    .rx_txen_o   (hdmi_rx_txen),
    .tx_clk_o    (hdmi_tx_clk),
    .tx_o        (hdmi_tx)
  );

endmodule
