// SPDX-License-Identifier: SHL-2.1
// SPDX-FileCopyrightText: 2024 RVLab Contributors
//
// Testbench for student_hdmi with a small video frame.
//
// A camera model made of student_tmds_tx lanes sends a 64x40 picture
// (84x46 with blanking) at the 720p pixel clock. Each data lane has a
// different delay, so the receiver must find a different tap or bitslip for
// each lane. The DUT runs with small parameters: an 8x8 capture with step 2,
// and a 256-cycle alignment window.
//
// Checks:
//   1. All three lanes lock, and the measured size is 64 x 40.
//   2. The output (stage E, before the serialisers) shows the input only
//      inside the capture square, with a white frame, and black elsewhere.
//   3. A capture returns the expected 8x8 pixels over the bus.
//   4. A depth map written over the bus appears in the depth panel through
//      the colour map.
// The output serialisers use the same student_tmds_tx as the camera model,
// whose words the receiver decodes here, so they are covered by check 1.

module student_hdmi_tb;

  localparam int HA = 64, HT = 84, VA = 40, VT = 46;
  localparam int CAP_N = 8, CAP_STEP = 2, CAP_X0 = 20, CAP_Y0 = 4;
  localparam int DEP_STEP = 1, DEP_X0 = HA - CAP_N * DEP_STEP, DEP_Y0 = 0;

  // --------------------------------------------------------------- clocks

  logic clk = 1'b0;          // 50 MHz system clock
  always #10000 clk = ~clk;

  // camera: 74.25 MHz pixel clock, 5x serial clock, phase aligned
  logic cpix = 1'b0, cser = 1'b0;
  always #1347 cser = ~cser;
  initial forever begin
    cpix = 1'b1; repeat (5) @(posedge cser or negedge cser);
    cpix = 1'b0; repeat (5) @(posedge cser or negedge cser);
  end

  // ---------------------------------------------------------- camera model

  function automatic logic [23:0] pixel(input int x, input int y);
    return {8'(x * 4), 8'(y * 6 + 3), 8'(x ^ (y * 3))};
  endfunction

  int cx = 0, cy = 0;
  logic c_rst = 1'b1;
  always_ff @(posedge cpix) begin
    if (cx == HT - 1) begin
      cx <= 0;
      cy <= (cy == VT - 1) ? 0 : cy + 1;
    end else begin
      cx <= cx + 1;
    end
  end

  logic        c_de;
  logic        c_hs, c_vs;
  logic [23:0] c_rgb;
  assign c_de  = (cx < HA) && (cy < VA);
  assign c_hs  = (cx >= HA + 4) && (cx < HA + 10);
  assign c_vs  = (cy >= VA + 2) && (cy < VA + 4);
  assign c_rgb = pixel(cx, cy);

  logic [2:0] cam_ser;
  logic       cam_clk_ser;
  for (genvar i = 0; i < 3; i++) begin : g_cam
    student_tmds_tx lane_i (
      .clk_pix_i(cpix),
      .clk_ser_i(cser),
      .rst_i    (c_rst),
      .de_i     (c_de),
      .d_i      (c_rgb[8*i +: 8]),
      .c_i      ((i == 0) ? {c_vs, c_hs} : 2'b00),
      .raw_i    ('0),
      .serial_o (cam_ser[i])
    );
  end

  // Different lane delays: 0.3, 0.9 and 1.6 bit periods.
  logic [2:0] rx;
  assign #400  rx[0] = cam_ser[0];
  assign #1200 rx[1] = cam_ser[1];
  assign #2150 rx[2] = cam_ser[2];

  // ------------------------------------------------------------------ DUT

  tlul_pkg::tl_d2h_t tl_d2h;
  tlul_pkg::tl_h2d_t tl_h2d;
  logic rst_n;
  logic [2:0] tx;
  logic tx_clk, sda_oe;

  student_hdmi #(
    .CAP_N      (CAP_N),
    .CAP_STEP   (CAP_STEP),
    .CAP_X0     (CAP_X0),
    .CAP_Y0     (CAP_Y0),
    .DEP_STEP   (DEP_STEP),
    .DEP_X0     (DEP_X0),
    .DEP_Y0     (DEP_Y0),
    .MEAS_CYCLES(256),
    .MMCM_WAIT  (4000)
  ) dut (
    .clk_i      (clk),
    .rst_ni     (rst_n),
    .tl_i       (tl_h2d),
    .tl_o       (tl_d2h),
    .rx_clk_i   (cpix),
    .rx_i       (rx),
    .rx_scl_i   (1'b1),
    .rx_sda_i   (1'b1),
    .rx_sda_oe_o(sda_oe),
    .rx_hpa_o   (),
    .rx_txen_o  (),
    .tx_clk_o   (tx_clk),
    .tx_o       (tx)
  );

  tlul_test_host #(.VERBOSE(1'b0)) bus (
    .clk_i (clk),
    .rst_no(rst_n),
    .tl_i  (tl_d2h),
    .tl_o  (tl_h2d)
  );

  // ------------------------------------------------------- output checker
  //
  // Stage E of the DUT, with its own x/y count. Inside the capture square,
  // output pixel (x, y) must equal input pixel (x, y). On the white frame it
  // must be white, and elsewhere black. In the depth panel (top right, drawn
  // on top) it must equal CMAP[depth].

  int errors = 0;
  int ox = 0, oy = -1;
  logic ode_p = 1'b0, ovs_p = 1'b0, opend = 1'b0;
  logic check_left = 1'b0, check_depth = 1'b0;
  int   n_left = 0, n_depth = 0;
  logic [7:0] depth_ref [CAP_N * CAP_N];

  function automatic logic on_frame(input int x, input int y);
    int fx0 = CAP_X0, span = CAP_N * CAP_STEP;
    return ((x == fx0 - 1 || x == fx0 + span) && y >= CAP_Y0 - 1 && y <= CAP_Y0 + span)
        || ((y == CAP_Y0 - 1 || y == CAP_Y0 + span) && x >= fx0 - 1 && x <= fx0 + span);
  endfunction

  function automatic logic in_dep(input int x, input int y);
    return x >= DEP_X0 && x < DEP_X0 + CAP_N * DEP_STEP
        && y >= DEP_Y0 && y < DEP_Y0 + CAP_N * DEP_STEP;
  endfunction

  always @(posedge dut.clk_pix) begin
    if (dut.e_vs != ovs_p) opend <= 1'b1;
    ovs_p <= dut.e_vs;
    if (dut.e_de) begin
      int x, y;
      x = ode_p ? ox + 1 : 0;
      y = ode_p ? oy : (opend ? 0 : oy + 1);
      if (!ode_p) opend <= 1'b0;
      ox <= x;
      oy <= y;
      if (check_left && !in_dep(x, y)) begin
        logic [23:0] want;
        if (on_frame(x, y))
          want = 24'hFFFFFF;
        else if (x >= CAP_X0 && x < CAP_X0 + CAP_N * CAP_STEP
                 && y >= CAP_Y0 && y < CAP_Y0 + CAP_N * CAP_STEP)
          want = pixel(x, y);
        else
          want = 24'h000000;
        n_left++;
        if (dut.e_rgb !== want) begin
          errors++;
          if (errors < 10)
            $display("ERROR camera area (%0d,%0d): got %06x want %06x",
                     x, y, dut.e_rgb, want);
        end
      end
      if (check_depth && in_dep(x, y)) begin
        logic [23:0] want;
        want = dut.CMAP[depth_ref[((y - DEP_Y0) / DEP_STEP) * CAP_N + (x - DEP_X0) / DEP_STEP]];
        n_depth++;
        if (dut.e_rgb !== want) begin
          errors++;
          if (errors < 10)
            $display("ERROR depth panel (%0d,%0d): got %06x want %06x",
                     x, y, dut.e_rgb, want);
        end
      end
    end
    ode_p <= dut.e_de;
  end

  // ----------------------------------------------------------------- test

  initial begin
    logic [31:0] r;
    int t;

    bus.reset();
    repeat (20) @(posedge cpix);
    c_rst = 1'b0;

    // 1. Lock
    t = 0;
    do begin
      bus.wait_cycles(1000);
      bus.get_word(32'h4, r);
      t++;
      if (t % 20 == 0) begin
        logic [31:0] l;
        bus.get_word(32'hC, l);
        $display("%t: status %h lanes %h", $time, r, l);
      end
    end while (r[1] !== 1'b1 && t < 400);
    bus.get_word(32'hC, r);
    $display("lanes: %08x  (per lane {locked, slip, tap})", r);
    for (int i = 0; i < 3; i++)
      $display("  lane %0d: locked %0d slip %0d tap %0d", i, r[10*i+9], r[10*i+5 +: 4], r[10*i +: 5]);
    if (!r[9] || !r[19] || !r[29]) begin
      $display("ERROR: lanes did not lock");
      errors++;
      $display("student_hdmi_tb FAILED (%0d errors)", errors);
      $finish;
    end

    // let the size measurement see a full frame
    repeat (2 * HT * VT + 100) @(posedge cpix);
    bus.get_word(32'h8, r);
    $display("measured size: %0d x %0d", r[15:0], r[31:16]);
    if (r !== {16'(VA), 16'(HA)}) begin
      $display("ERROR: size should be %0d x %0d", HA, VA);
      errors++;
    end

    // 2. Camera panel
    check_left = 1'b1;
    repeat (HT * VT + 10) @(posedge cpix);
    $display("camera panel: %0d pixels checked", n_left);

    // 3. Capture
    bus.put_word(32'h0, 32'h1);
    t = 0;
    do begin
      bus.wait_cycles(200);
      bus.get_word(32'h4, r);
      t++;
    end while (r[0] !== 1'b1 && t < 200);
    if (r[0] !== 1'b1) begin
      $display("ERROR: capture did not complete");
      errors++;
    end
    for (int i = 0; i < CAP_N * CAP_N; i++) begin
      logic [23:0] want;
      want = pixel(CAP_X0 + (i % CAP_N) * CAP_STEP, CAP_Y0 + (i / CAP_N) * CAP_STEP);
      bus.get_word(32'h1_0000 + 4 * i, r);
      if (r !== {8'h00, want}) begin
        errors++;
        if (errors < 10) $display("ERROR capture[%0d]: got %08x want %08x", i, r, want);
      end
    end
    $display("capture: %0d pixels checked", CAP_N * CAP_N);

    // 4. Depth panel
    for (int i = 0; i < CAP_N * CAP_N; i++) depth_ref[i] = 8'(i * 37 + 5);
    for (int i = 0; i < CAP_N * CAP_N; i += 4)
      bus.put_word(32'h4000 + i, {depth_ref[i+3], depth_ref[i+2], depth_ref[i+1], depth_ref[i]});
    repeat (HT * VT + 10) @(posedge cpix);
    check_depth = 1'b1;
    repeat (HT * VT + 10) @(posedge cpix);
    $display("depth panel: %0d pixels checked", n_depth);
    if (n_left == 0 || n_depth == 0) begin
      $display("ERROR: a panel was never checked");
      errors++;
    end

    if (errors == 0) $display("student_hdmi_tb PASSED");
    else             $display("student_hdmi_tb FAILED (%0d errors)", errors);
    $finish;
  end

  initial begin
    #50ms;
    $display("student_hdmi_tb FAILED (timeout)");
    $finish;
  end

endmodule
