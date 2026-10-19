// SPDX-License-Identifier: SHL-2.1
// SPDX-FileCopyrightText: 2024 RVLab Contributors
//
// HDMI camera input, HDMI monitor output, and the two frame buffers between
// them and the CPU.
//
// Data path
// ---------
//
//   camera -> 3 x student_tmds_rx -> lane bonding -> video pipeline
//          -> 3 x student_tmds_tx -> monitor
//
// The output uses the input's pixel clock and timing: every input pixel
// produces one output pixel, a fixed number of cycles later. There is only
// one video clock domain, and the monitor gets the same video mode as the
// camera sends (1280x720 at 60 Hz, which student_edid asks for). Without a
// camera there is no output signal.
//
// The output picture, for the default parameters:
//
//   x 0..639      the camera picture, input columns 320..959 (the centre),
//                 one line late. A white frame marks the part the model sees.
//   x 640..1269   the depth map, CAP_N x CAP_N pixels, each shown as a
//   y 45..674     CAP_STEP x CAP_STEP square, through an inferno colour map.
//   elsewhere     black.
//
// Capture: on request (CTRL.grab), one whole input frame is sampled: every
// CAP_STEP-th pixel of every CAP_STEP-th line, inside the CAP_N*CAP_STEP
// square at (CAP_X0, CAP_Y0). This is the centre 630x630 of a 720p frame
// for the defaults. The CPU reads the CAP_N x CAP_N RGB pixels from the
// capture RAM, runs the model, and writes the depth map, one byte per
// pixel, to the depth RAM, which the monitor shows from then on.
//
// Clocks
// ------
//
//   clk_i     50 MHz system clock: bus, registers, EDID.
//   clk_pix   74.25 MHz, from the camera's TMDS clock through an MMCM.
//   clk_ser   5 x clk_pix, same MMCM, for the SERDES (DDR, 10 bits/pixel).
//   clk_ref   200 MHz from clk_i, for IDELAYCTRL.
//
// The two RAMs have one port in each domain. Control bits cross with
// two-flop synchronisers; the grab request and its completion cross as
// toggles. The status words in RES and LANES cross with two flops as well;
// they are static once the input is stable and are meant for debugging.
//
// Bus map (offsets in the 128 KB window at 0x2002_0000)
// -----------------------------------------------------
//
//   0x0_0000  CTRL    W: bit 0 = 1 requests one capture. bit 1 shows colour
//                     bars instead of the depth map. bit 2 hides the white
//                     capture frame. R: bits 1 and 2 as written.
//   0x0_0004  STATUS  bit 0: the last requested capture is complete.
//                     bit 1: all three input lanes are locked.
//                     bit 2: the input MMCM is locked.
//                     bit 3: IDELAYCTRL is ready.
//   0x0_0008  RES     measured input size: {lines[15:0], pixels per line[15:0]}
//   0x0_000C  LANES   per lane i, bits [10i+9 : 10i] = {locked, slip[3:0], tap[4:0]}
//   0x0_0010  GEOM    {CAP_STEP[15:0], CAP_N[15:0]}
//   0x0_4000  depth RAM, CAP_N*CAP_N bytes, row-major, 0 = far, 255 = near
//   0x1_0000  capture RAM, CAP_N*CAP_N words, row-major, {8'h0, R, G, B}

module student_hdmi #(
  parameter int unsigned CAP_N       = 126,
  parameter int unsigned CAP_STEP    = 5,
  parameter int unsigned CAP_X0      = 325,
  parameter int unsigned CAP_Y0      = 45,
  parameter int unsigned LEFT_X0     = 320,    // first input column shown
  parameter int unsigned LEFT_W      = 640,    // width of the camera panel
  parameter int unsigned DEP_X0      = 640,    // position of the depth panel
  parameter int unsigned DEP_Y0      = 45,
  parameter int unsigned MEAS_CYCLES = 65536,  // lane alignment window
  parameter int unsigned MMCM_WAIT   = 1 << 20 // clk_i cycles unlocked before an MMCM reset
) (
  input  logic clk_i,
  input  logic rst_ni,

  input  tlul_pkg::tl_h2d_t tl_i,
  output tlul_pkg::tl_d2h_t tl_o,

  input  logic       rx_clk_i,     // TMDS clock, from IBUFDS
  input  logic [2:0] rx_i,         // TMDS data, from IBUFDS
  input  logic       rx_scl_i,
  input  logic       rx_sda_i,
  output logic       rx_sda_oe_o,
  output logic       rx_hpa_o,     // hot plug: tells the camera a sink is present
  output logic       rx_txen_o,

  output logic       tx_clk_o,     // to OBUFDS
  output logic [2:0] tx_o          // to OBUFDS
);

  localparam int unsigned NPIX = CAP_N * CAP_N;
  localparam int unsigned CAW  = $clog2(NPIX);          // capture RAM address
  localparam int unsigned DWW  = $clog2((NPIX + 3) / 4); // depth RAM word address
  localparam int unsigned SPAN = CAP_N * CAP_STEP;
  localparam int unsigned RECIP = (65536 + CAP_STEP - 1) / CAP_STEP;
  localparam int unsigned LBW  = $clog2(LEFT_W);

  assign rx_hpa_o  = 1'b1;
  assign rx_txen_o = 1'b1;

  // ================================================================ clocks

  logic clk_ref, clk_ref_mmcm, ref_fb, ref_locked;
  logic clk_pix, clk_ser, clk_pix_mmcm, clk_ser_mmcm, rx_fb, rx_locked;
  logic rx_mmcm_rst_q;
  logic dly_rdy;

  MMCME2_BASE #(
    .CLKIN1_PERIOD   (20.0),
    .CLKFBOUT_MULT_F (20.0),    // VCO 1000 MHz
    .CLKOUT0_DIVIDE_F(5.0),     // 200 MHz
    .DIVCLK_DIVIDE   (1)
  ) ref_mmcm_i (
    .CLKIN1  (clk_i),
    .CLKFBIN (ref_fb),
    .CLKFBOUT(ref_fb),
    .CLKFBOUTB(),
    .CLKOUT0 (clk_ref_mmcm),
    .CLKOUT0B(), .CLKOUT1(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
    .CLKOUT3 (), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
    .LOCKED  (ref_locked),
    .PWRDWN  (1'b0),
    .RST     (~rst_ni)
  );
  BUFG ref_bufg_i (.I(clk_ref_mmcm), .O(clk_ref));

  (* IODELAY_GROUP = "HDMI-RX" *)
  IDELAYCTRL dlyctrl_i (
    .RDY   (dly_rdy),
    .REFCLK(clk_ref),
    .RST   (~ref_locked)
  );

  MMCME2_BASE #(
    .CLKIN1_PERIOD   (13.468),
    .CLKFBOUT_MULT_F (10.0),    // VCO 742.5 MHz
    .CLKOUT0_DIVIDE_F(10.0),    // pixel clock
    .CLKOUT1_DIVIDE  (2),       // serial clock, 5 x pixel
    .DIVCLK_DIVIDE   (1)
  ) rx_mmcm_i (
    .CLKIN1  (rx_clk_i),
    .CLKFBIN (rx_fb),
    .CLKFBOUT(rx_fb),
    .CLKFBOUTB(),
    .CLKOUT0 (clk_pix_mmcm),
    .CLKOUT1 (clk_ser_mmcm),
    .CLKOUT0B(), .CLKOUT1B(), .CLKOUT2(), .CLKOUT2B(),
    .CLKOUT3 (), .CLKOUT3B(), .CLKOUT4(), .CLKOUT5(), .CLKOUT6(),
    .LOCKED  (rx_locked),
    .PWRDWN  (1'b0),
    .RST     (rx_mmcm_rst_q)
  );
  BUFG pix_bufg_i (.I(clk_pix_mmcm), .O(clk_pix));
  BUFG ser_bufg_i (.I(clk_ser_mmcm), .O(clk_ser));

  // If the camera is unplugged, or changes its clock, the MMCM loses lock.
  // After MMCM_WAIT cycles without lock, reset it so it can lock again.
  logic [1:0]  rx_locked_s;
  logic [31:0] unl_q;
  always_ff @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      rx_locked_s   <= '0;
      unl_q         <= '0;
      rx_mmcm_rst_q <= 1'b1;
    end else begin
      rx_locked_s <= {rx_locked_s[0], rx_locked};
      if (rx_locked_s[1]) begin
        unl_q         <= '0;
        rx_mmcm_rst_q <= 1'b0;
      end else begin
        unl_q <= unl_q + 1'b1;
        if (unl_q == 32'(MMCM_WAIT - 1)) rx_mmcm_rst_q <= 1'b1;
        if (unl_q == 32'(MMCM_WAIT + 15)) begin
          rx_mmcm_rst_q <= 1'b0;
          unl_q         <= '0;
        end
      end
    end
  end

  // Pixel-domain reset: asserted at once, released four pixel clocks after
  // the MMCM and IDELAYCTRL are both ready. pix_ok comes from a flop, not a
  // LUT, so it cannot glitch on the asynchronous preset.
  logic       pix_ok, pix_ok_s;   // two-flop synchroniser into clk_i
  logic [3:0] prst_q;
  logic       rst_pix;
  always_ff @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      pix_ok_s <= 1'b0;
      pix_ok   <= 1'b0;
    end else begin
      pix_ok_s <= rx_locked & dly_rdy;
      pix_ok   <= pix_ok_s;
    end
  end
  always_ff @(posedge clk_pix, negedge pix_ok) begin
    if (!pix_ok) prst_q <= '1;
    else         prst_q <= {prst_q[2:0], 1'b0};
  end
  assign rst_pix = prst_q[3];

  // ============================================================ input lanes

  logic [2:0] l_locked, l_de;
  logic [7:0] l_d [3];
  logic [1:0] l_c [3];
  logic [4:0] l_tap [3];
  logic [3:0] l_slip [3];

  for (genvar i = 0; i < 3; i++) begin : g_rx
    student_tmds_rx #(
      .MEAS_CYCLES(MEAS_CYCLES)
    ) lane_i (
      .clk_pix_i(clk_pix),
      .clk_ser_i(clk_ser),
      .rst_i    (rst_pix),
      .serial_i (rx_i[i]),
      .locked_o (l_locked[i]),
      .tap_o    (l_tap[i]),
      .slip_o   (l_slip[i]),
      .de_o     (l_de[i]),
      .d_o      (l_d[i]),
      .c_o      (l_c[i])
    );
  end

  // ----------------------------------------------------------- lane bonding
  //
  // The three lanes can be a few pixels apart after alignment. Each lane
  // goes through a 4-deep delay line. When active video starts (de rises),
  // the lanes' start times are compared within an 8-cycle window, and each
  // lane is delayed so that all three start together.

  logic [3:0]  sr_de [3];
  logic [7:0]  sr_d  [3][4];
  logic [1:0]  sr_c  [3][4];
  logic [2:0]  de_p;
  logic [1:0]  dly_q [3];
  logic        win_q;
  logic [2:0]  wcnt_q;
  logic [2:0]  seen_q;
  logic [2:0]  t_q [3];

  logic [2:0] rise, seen_n;
  logic [2:0] t_n [3];
  logic [2:0] tmax;
  always_comb begin
    rise   = l_de & ~de_p;
    seen_n = seen_q;
    for (int i = 0; i < 3; i++) begin
      t_n[i] = t_q[i];
      if (rise[i] && !seen_q[i]) begin
        seen_n[i] = 1'b1;
        t_n[i]    = win_q ? wcnt_q + 3'd1 : 3'd0;
      end
    end
    tmax = t_n[0];
    for (int i = 1; i < 3; i++) if (t_n[i] > tmax) tmax = t_n[i];
  end

  always_ff @(posedge clk_pix) begin
    if (rst_pix) begin
      de_p   <= '0;
      win_q  <= 1'b0;
      wcnt_q <= '0;
      seen_q <= '0;
      for (int i = 0; i < 3; i++) begin
        dly_q[i] <= '0;
        t_q[i]   <= '0;
      end
    end else begin
      de_p <= l_de;
      if (!win_q) begin
        if (|rise) begin
          win_q  <= 1'b1;
          wcnt_q <= '0;
          seen_q <= seen_n;
          for (int i = 0; i < 3; i++) t_q[i] <= t_n[i];
        end
      end else begin
        wcnt_q <= wcnt_q + 1'b1;
        seen_q <= seen_n;
        for (int i = 0; i < 3; i++) t_q[i] <= t_n[i];
        if (wcnt_q == 3'd6) begin
          win_q  <= 1'b0;
          seen_q <= '0;
          if (&seen_n && tmax <= 3'd3)
            for (int i = 0; i < 3; i++) dly_q[i] <= 2'(tmax - t_n[i]);
        end
      end
    end
  end

  always_ff @(posedge clk_pix) begin
    for (int i = 0; i < 3; i++) begin
      sr_de[i] <= {sr_de[i][2:0], l_de[i]};
      sr_d[i][0] <= l_d[i];
      sr_c[i][0] <= l_c[i];
      for (int k = 1; k < 4; k++) begin
        sr_d[i][k] <= sr_d[i][k-1];
        sr_c[i][k] <= sr_c[i][k-1];
      end
    end
  end

  // Bonded video. Lane 0 (blue) carries hsync and vsync.
  logic        v_de, v_hs, v_vs;
  logic [23:0] v_rgb;
  logic        all_locked;
  assign all_locked = &l_locked;
  always_ff @(posedge clk_pix) begin
    v_de  <= all_locked & sr_de[0][dly_q[0]];
    // The control bits are only sent in blanking. Hold them during data.
    if (!sr_de[0][dly_q[0]]) begin
      v_hs <= sr_c[0][dly_q[0]][0];
      v_vs <= sr_c[0][dly_q[0]][1];
    end
    v_rgb <= {sr_d[2][dly_q[2]], sr_d[1][dly_q[1]], sr_d[0][dly_q[0]]};
  end

  // ========================================================= video pipeline
  //
  // Stage A: pixel position. x counts pixels within the active line, y
  // counts active lines; y restarts at the first active line after a vsync
  // edge.

  logic        vde_p, vvs_p, fpend_q;
  logic [11:0] xl_q, yl_q;
  logic [11:0] x_c, y_c;
  logic        lstart;
  logic [15:0] width_q, height_q;

  assign lstart = v_de & ~vde_p;
  assign x_c    = lstart ? 12'd0 : xl_q + 1'b1;
  assign y_c    = lstart ? (fpend_q ? 12'd0 : yl_q + 1'b1) : yl_q;

  logic        a_de, a_hs, a_vs, a_ls, a_fs;
  logic [23:0] a_rgb;
  logic [11:0] a_x, a_y;

  always_ff @(posedge clk_pix) begin
    if (rst_pix) begin
      vde_p    <= 1'b0;
      vvs_p    <= 1'b0;
      fpend_q  <= 1'b0;
      xl_q     <= '0;
      yl_q     <= '0;
      width_q  <= '0;
      height_q <= '0;
    end else begin
      vde_p <= v_de;
      vvs_p <= v_vs;
      if (v_vs != vvs_p) fpend_q <= 1'b1;
      if (v_de) xl_q <= x_c;
      if (lstart) begin
        yl_q <= y_c;
        if (fpend_q) begin
          fpend_q  <= 1'b0;
          height_q <= 16'(yl_q) + 1'b1;
        end
      end
      if (!v_de && vde_p) width_q <= 16'(xl_q) + 1'b1;
    end
  end

  always_ff @(posedge clk_pix) begin
    a_de  <= v_de;
    a_hs  <= v_hs;
    a_vs  <= v_vs;
    a_rgb <= v_rgb;
    a_x   <= x_c;
    a_y   <= y_c;
    a_ls  <= lstart;
    a_fs  <= lstart & fpend_q;
  end

  // ------------------------------------------------------ CDC: control bits

  logic       grab_tog_q;        // clk_i: toggles on each request
  logic       bars_q, noframe_q; // clk_i
  logic [2:0] grab_s, bars_s, nof_s;
  logic       done_tog_q;        // clk_pix: equals grab_tog once captured
  logic [1:0] done_s;
  logic       cap_act_q;         // clk_pix: capturing this frame
  logic       cap_tgt_q;

  always_ff @(posedge clk_pix) begin
    grab_s <= {grab_s[1:0], grab_tog_q};
    bars_s <= {bars_s[1:0], bars_q};
    nof_s  <= {nof_s[1:0], noframe_q};
  end

  always_ff @(posedge clk_pix) begin
    if (rst_pix) begin
      cap_act_q  <= 1'b0;
      cap_tgt_q  <= 1'b0;
      done_tog_q <= 1'b0;
    end else if (a_de && a_fs) begin
      // A new frame starts. End the capture of the previous one, or start
      // one if a request is open.
      if (cap_act_q) begin
        cap_act_q  <= 1'b0;
        done_tog_q <= cap_tgt_q;
      end else if (grab_s[2] != done_tog_q) begin
        cap_act_q <= 1'b1;
        cap_tgt_q <= grab_s[2];
      end
    end
  end

  // ---------------------------------------------- stage B: region and index
  //
  // (v - origin) / CAP_STEP by multiplying with 2^16 / CAP_STEP, rounded up.
  // This is exact for the coordinates here (v < 2^12).

  function automatic logic [11:0] div_step(input logic [11:0] v);
    logic [31:0] p;
    p = 32'(v) * 32'(RECIP);
    return p[27:16];
  endfunction

  logic        b_de, b_hs, b_vs;
  logic [23:0] b_rgb;
  logic [11:0] b_x, b_y;
  logic        b_capx, b_capy, b_capk;     // inside the capture square, on the grid
  logic        b_depx, b_depy;
  logic [11:0] b_cx, b_cy, b_dx, b_dy;
  logic        b_cap;

  logic [11:0] cxr, cyr, dxr, dyr;
  assign cxr = a_x - 12'(CAP_X0);
  assign cyr = a_y - 12'(CAP_Y0);
  assign dxr = a_x - 12'(DEP_X0);
  assign dyr = a_y - 12'(DEP_Y0);

  always_ff @(posedge clk_pix) begin
    b_de   <= a_de;
    b_hs   <= a_hs;
    b_vs   <= a_vs;
    b_rgb  <= a_rgb;
    b_x    <= a_x;
    b_y    <= a_y;
    b_capx <= (a_x >= 12'(CAP_X0)) && (a_x < 12'(CAP_X0 + SPAN));
    b_capy <= (a_y >= 12'(CAP_Y0)) && (a_y < 12'(CAP_Y0 + SPAN));
    b_depx <= (a_x >= 12'(DEP_X0)) && (a_x < 12'(DEP_X0 + SPAN));
    b_depy <= (a_y >= 12'(DEP_Y0)) && (a_y < 12'(DEP_Y0 + SPAN));
    b_cx   <= div_step(cxr);
    b_cy   <= div_step(cyr);
    b_dx   <= div_step(dxr);
    b_dy   <= div_step(dyr);
    b_capk <= (div_step(cxr) * 12'(CAP_STEP) == cxr) && (div_step(cyr) * 12'(CAP_STEP) == cyr);
    b_cap  <= cap_act_q;
  end

  // ------------------------------------------- stage C: addresses, capture

  logic        c_de, c_hs, c_vs;
  logic [11:0] c_x, c_y;
  logic        c_dep;
  logic [2:0]  c_bar;     // colour bar index, 0..7 across the depth panel
  logic [CAW-1:0] c_daddr;
  logic        cap_we_q;
  logic [CAW-1:0] cap_wa_q;
  logic [23:0] cap_wd_q;

  always_ff @(posedge clk_pix) begin
    c_de     <= b_de;
    c_hs     <= b_hs;
    c_vs     <= b_vs;
    c_x      <= b_x;
    c_y      <= b_y;
    c_dep    <= b_depx & b_depy;
    // 8 * b_dx / CAP_N, as a multiply by floor(2^13 / CAP_N) and a shift
    c_bar    <= 3'((32'(b_dx) * 32'(8192 / CAP_N)) >> 10);
    c_daddr  <= CAW'(b_dy * 12'(CAP_N)) + CAW'(b_dx);
    cap_we_q <= b_de & b_cap & b_capx & b_capy & b_capk;
    cap_wa_q <= CAW'(b_cy * 12'(CAP_N)) + CAW'(b_cx);
    cap_wd_q <= b_rgb;
  end

  // Capture RAM: written here, read by the bus in clk_i.
  (* ram_style = "block" *) logic [23:0] cap_ram [2**CAW];
  always_ff @(posedge clk_pix) if (cap_we_q) cap_ram[cap_wa_q] <= cap_wd_q;

  // Line buffer: input columns LEFT_X0 .. LEFT_X0+LEFT_W-1 of this line,
  // read back as columns 0 .. LEFT_W-1 of the next line. A column is always
  // read before the same line overwrites it, since LEFT_X0 > 0.
  (* ram_style = "block" *) logic [23:0] lb_ram [2**LBW];
  logic [23:0] lb_rd_q;
  always_ff @(posedge clk_pix) begin
    if (a_de && a_x >= 12'(LEFT_X0) && a_x < 12'(LEFT_X0 + LEFT_W))
      lb_ram[LBW'(a_x - 12'(LEFT_X0))] <= a_rgb;
    lb_rd_q <= lb_ram[LBW'(a_x)];
  end
  // lb_rd_q lines up with stage B, lb_b with stage C, lb_d with stage D.
  logic [23:0] lb_b;
  always_ff @(posedge clk_pix) lb_b <= lb_rd_q;

  // ------------------------------------------------ stage D: depth RAM read

  (* ram_style = "block" *) logic [31:0] dep_ram [2**DWW];
  logic [31:0] dep_rd_q;
  logic [1:0]  d_byte;
  logic        d_de, d_hs, d_vs, d_dep;
  logic [2:0]  d_bar;
  logic [11:0] d_x, d_y;
  logic [23:0] lb_d;

  always_ff @(posedge clk_pix) begin
    dep_rd_q <= dep_ram[DWW'(c_daddr >> 2)];
    d_byte   <= c_daddr[1:0];
    d_de     <= c_de;
    d_hs     <= c_hs;
    d_vs     <= c_vs;
    d_dep    <= c_dep;
    d_bar    <= c_bar;
    d_x      <= c_x;
    d_y      <= c_y;
    lb_d     <= lb_b;
  end

  // ------------------------------------------- stage E: colour map, compose

  localparam logic [23:0] CMAP [256] = '{
    24'h000004, 24'h010006, 24'h020108, 24'h03010A,
    24'h04020D, 24'h05020F, 24'h060211, 24'h070313,
    24'h080315, 24'h090317, 24'h0A0419, 24'h0B041B,
    24'h0C051E, 24'h0D0520, 24'h0E0522, 24'h0F0624,
    24'h100626, 24'h110628, 24'h12072A, 24'h12072D,
    24'h13082F, 24'h140831, 24'h150833, 24'h160935,
    24'h170937, 24'h180939, 24'h190A3B, 24'h1A0A3E,
    24'h1B0B40, 24'h1C0B42, 24'h1D0B44, 24'h1E0C46,
    24'h1F0C48, 24'h210C49, 24'h230C4A, 24'h240C4C,
    24'h260C4D, 24'h280C4E, 24'h290D4F, 24'h2B0D50,
    24'h2D0D51, 24'h2E0D53, 24'h300D54, 24'h320D55,
    24'h340D56, 24'h350D57, 24'h370D58, 24'h390D5A,
    24'h3A0E5B, 24'h3C0E5C, 24'h3E0E5D, 24'h3F0E5E,
    24'h410E5F, 24'h430E61, 24'h440E62, 24'h460E63,
    24'h480E64, 24'h4A0E65, 24'h4B0E66, 24'h4D0F67,
    24'h4F0F69, 24'h500F6A, 24'h520F6B, 24'h540F6C,
    24'h550F6D, 24'h57106D, 24'h59106D, 24'h5A116D,
    24'h5C126D, 24'h5D126D, 24'h5F136C, 24'h61136C,
    24'h62146C, 24'h64156C, 24'h65156C, 24'h67166C,
    24'h69166C, 24'h6A176C, 24'h6C176C, 24'h6D186C,
    24'h6F196B, 24'h71196B, 24'h721A6B, 24'h741A6B,
    24'h751B6B, 24'h771C6B, 24'h791C6B, 24'h7A1D6B,
    24'h7C1D6B, 24'h7D1E6B, 24'h7F1F6B, 24'h811F6A,
    24'h82206A, 24'h84206A, 24'h85216A, 24'h87226A,
    24'h89226A, 24'h8A2369, 24'h8C2368, 24'h8D2468,
    24'h8F2567, 24'h902566, 24'h922666, 24'h942765,
    24'h952764, 24'h972864, 24'h982963, 24'h9A2963,
    24'h9B2A62, 24'h9D2A61, 24'h9F2B61, 24'hA02C60,
    24'hA22C5F, 24'hA32D5F, 24'hA52E5E, 24'hA62E5D,
    24'hA82F5D, 24'hAA2F5C, 24'hAB305B, 24'hAD315B,
    24'hAE315A, 24'hB03259, 24'hB13359, 24'hB33358,
    24'hB53457, 24'hB63457, 24'hB83556, 24'hB93655,
    24'hBB3754, 24'hBC3853, 24'hBD3952, 24'hBF3A51,
    24'hC03B50, 24'hC13C4F, 24'hC23D4E, 24'hC43E4D,
    24'hC53F4C, 24'hC6404B, 24'hC8424A, 24'hC94349,
    24'hCA4448, 24'hCB4547, 24'hCD4646, 24'hCE4744,
    24'hCF4843, 24'hD14942, 24'hD24A41, 24'hD34B40,
    24'hD44D3F, 24'hD64E3E, 24'hD74F3D, 24'hD8503C,
    24'hDA513B, 24'hDB523A, 24'hDC5339, 24'hDD5438,
    24'hDF5537, 24'hE05636, 24'hE15734, 24'hE35933,
    24'hE35A32, 24'hE45C31, 24'hE55D30, 24'hE65F2E,
    24'hE6602D, 24'hE7622C, 24'hE8642A, 24'hE86529,
    24'hE96728, 24'hEA6827, 24'hEA6A25, 24'hEB6C24,
    24'hEC6D23, 24'hEC6F21, 24'hED7020, 24'hEE721F,
    24'hEE741E, 24'hEF751C, 24'hF0771B, 24'hF1781A,
    24'hF17A18, 24'hF27C17, 24'hF37D16, 24'hF37F15,
    24'hF48013, 24'hF58212, 24'hF58411, 24'hF6850F,
    24'hF7870E, 24'hF7880D, 24'hF88A0C, 24'hF98C0A,
    24'hF98D0B, 24'hF98F0C, 24'hF9910D, 24'hF9930F,
    24'hF99510, 24'hF99711, 24'hF99912, 24'hF99B14,
    24'hF99D15, 24'hF99F16, 24'hF9A117, 24'hF9A219,
    24'hF9A41A, 24'hF9A61B, 24'hF9A81D, 24'hF9AA1E,
    24'hF9AC1F, 24'hF9AE20, 24'hF9B022, 24'hF9B223,
    24'hF9B424, 24'hF9B625, 24'hF9B827, 24'hF9B928,
    24'hF9BB29, 24'hF9BD2A, 24'hF9BF2C, 24'hF9C12D,
    24'hF9C32E, 24'hF9C52F, 24'hF9C731, 24'hF9C932,
    24'hF9CA35, 24'hF9CC39, 24'hF9CE3C, 24'hF9D040,
    24'hF9D143, 24'hFAD347, 24'hFAD54B, 24'hFAD64E,
    24'hFAD852, 24'hFADA55, 24'hFADB59, 24'hFADD5C,
    24'hFADF60, 24'hFAE164, 24'hFAE267, 24'hFAE46B,
    24'hFBE66E, 24'hFBE772, 24'hFBE976, 24'hFBEB79,
    24'hFBEC7D, 24'hFBEE80, 24'hFBF084, 24'hFBF187,
    24'hFBF38B, 24'hFBF58F, 24'hFCF792, 24'hFCF896,
    24'hFCFA99, 24'hFCFC9D, 24'hFCFDA0, 24'hFCFFA4
  };

  logic [7:0]  depth8;
  assign depth8 = dep_rd_q[8*d_byte +: 8];

  // Colour bars for testing the output without a model result.
  logic [23:0] bar;
  always_comb begin
    unique case (d_bar)
      3'd0: bar = 24'hFFFFFF;
      3'd1: bar = 24'hFFFF00;
      3'd2: bar = 24'h00FFFF;
      3'd3: bar = 24'h00FF00;
      3'd4: bar = 24'hFF00FF;
      3'd5: bar = 24'hFF0000;
      3'd6: bar = 24'h0000FF;
      default: bar = 24'h000000;
    endcase
  end

  // The white frame: the capture square, as seen in the camera panel.
  localparam int unsigned FX0 = CAP_X0 - LEFT_X0;
  logic on_frame;
  assign on_frame = !nof_s[2]
      && (((d_x == 12'(FX0 - 1) || d_x == 12'(FX0 + SPAN))
            && d_y >= 12'(CAP_Y0 - 1) && d_y <= 12'(CAP_Y0 + SPAN))
       || ((d_y == 12'(CAP_Y0 - 1) || d_y == 12'(CAP_Y0 + SPAN))
            && d_x >= 12'(FX0 - 1) && d_x <= 12'(FX0 + SPAN)));

  logic        e_de, e_hs, e_vs;
  logic [23:0] e_rgb;
  always_ff @(posedge clk_pix) begin
    e_de <= d_de;
    e_hs <= d_hs;
    e_vs <= d_vs;
    if (!d_de)                  e_rgb <= '0;
    else if (d_x < 12'(LEFT_W)) e_rgb <= on_frame ? 24'hFFFFFF : lb_d;
    else if (d_dep)             e_rgb <= bars_s[2] ? bar : CMAP[depth8];
    else                        e_rgb <= '0;
  end

  // ============================================================ output lanes

  for (genvar i = 0; i < 3; i++) begin : g_tx
    student_tmds_tx lane_i (
      .clk_pix_i(clk_pix),
      .clk_ser_i(clk_ser),
      .rst_i    (rst_pix),
      .de_i     (e_de),
      .d_i      (e_rgb[8*i +: 8]),
      .c_i      ((i == 0) ? {e_vs, e_hs} : 2'b00),
      .raw_i    ('0),
      .serial_o (tx_o[i])
    );
  end

  student_tmds_tx #(
    .RAW(1'b1)
  ) tx_clk_i (
    .clk_pix_i(clk_pix),
    .clk_ser_i(clk_ser),
    .rst_i    (rst_pix),
    .de_i     (1'b0),
    .d_i      ('0),
    .c_i      ('0),
    .raw_i    (10'b0000011111),
    .serial_o (tx_clk_o)
  );

  // =================================================================== EDID

  student_edid edid_i (
    .clk_i,
    .rst_ni,
    .scl_i   (rx_scl_i),
    .sda_i   (rx_sda_i),
    .sda_oe_o(rx_sda_oe_o)
  );

  // ==================================================================== bus

  logic        req, we;
  logic [14:0] addr;
  logic [31:0] wdata, wmask, rdata;
  logic        rvalid_q;

  tlul_adapter_sram #(
    .SramAw     (15),
    .SramDw     (32),
    .Outstanding(1)
  ) adapter_i (
    .clk_i,
    .rst_ni,
    .tl_i,
    .tl_o,
    .req_o   (req),
    .gnt_i   (1'b1),
    .we_o    (we),
    .addr_o  (addr),
    .wdata_o (wdata),
    .wmask_o (wmask),
    .rdata_i (rdata),
    .rvalid_i(rvalid_q),
    .rerror_i(2'b00)
  );

  logic sel_cap, sel_dep, sel_reg;
  assign sel_cap = addr[14];
  assign sel_dep = (addr[14:12] == 3'b001);
  assign sel_reg = (addr[14:12] == 3'b000);

  // Depth RAM: written by the bus (byte enables), read by the video side.
  always_ff @(posedge clk_i) begin
    if (req && we && sel_dep)
      for (int b = 0; b < 4; b++)
        if (wmask[8*b]) dep_ram[DWW'(addr[11:0])][8*b +: 8] <= wdata[8*b +: 8];
  end

  // Capture RAM read port.
  logic [23:0] cap_rd_q;
  always_ff @(posedge clk_i) cap_rd_q <= cap_ram[CAW'(addr[13:0])];

  // Status from the pixel domain.
  logic [2:0]  lock_s0, lock_s1;
  logic [31:0] res_s0, res_s1, lanes_s0, lanes_s1;
  logic [1:0]  dly_s, rxl_s;
  logic [29:0] lanes_w;
  for (genvar i = 0; i < 3; i++) begin : g_lanes
    assign lanes_w[10*i +: 10] = {l_locked[i], l_slip[i], l_tap[i]};
  end
  // Pixel-domain values are undefined while that clock does not run, so
  // they are sampled only while the MMCM is locked.
  always_ff @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      done_s   <= '0;
      lock_s0  <= '0;  lock_s1  <= '0;
      res_s0   <= '0;  res_s1   <= '0;
      lanes_s0 <= '0;  lanes_s1 <= '0;
      dly_s    <= '0;
      rxl_s    <= '0;
    end else begin
      done_s   <= {done_s[0], rxl_s[1] ? done_tog_q : grab_tog_q};
      lock_s0  <= rxl_s[1] ? l_locked : '0;           lock_s1  <= lock_s0;
      res_s0   <= rxl_s[1] ? {height_q, width_q} : '0; res_s1   <= res_s0;
      lanes_s0 <= rxl_s[1] ? 32'(lanes_w) : '0;       lanes_s1 <= lanes_s0;
      dly_s    <= {dly_s[0], dly_rdy};
      rxl_s    <= {rxl_s[0], rx_locked};
    end
  end

  logic [2:0] rsel_q;
  logic [2:0] ridx_q;
  always_ff @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      grab_tog_q <= 1'b0;
      bars_q     <= 1'b0;
      noframe_q  <= 1'b0;
      rvalid_q   <= 1'b0;
      rsel_q     <= '0;
      ridx_q     <= '0;
    end else begin
      rvalid_q <= req & ~we;
      rsel_q   <= {sel_cap, sel_dep, sel_reg};
      ridx_q   <= addr[2:0];
      if (req && we && sel_reg && addr[2:0] == 3'd0) begin
        if (wdata[0]) grab_tog_q <= ~grab_tog_q;
        bars_q    <= wdata[1];
        noframe_q <= wdata[2];
      end
    end
  end

  always_comb begin
    rdata = '0;
    if (rsel_q[2]) begin
      rdata = {8'h00, cap_rd_q};
    end else if (rsel_q[0]) begin
      unique case (ridx_q)
        3'd0: rdata = {29'd0, noframe_q, bars_q, 1'b0};
        3'd1: rdata = {28'd0, dly_s[1], rxl_s[1], &lock_s1, done_s[1] == grab_tog_q};
        3'd2: rdata = res_s1;
        3'd3: rdata = lanes_s1;
        3'd4: rdata = {16'(CAP_STEP), 16'(CAP_N)};
        default: rdata = '0;
      endcase
    end
  end

endmodule
