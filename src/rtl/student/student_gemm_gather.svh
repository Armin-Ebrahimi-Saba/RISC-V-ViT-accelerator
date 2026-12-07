// Included by student_gemm.sv inside module student_gemm.
// Gather walker: the im2col read path used for convolutions.
// This file is not a module. It uses the signals of student_gemm.

  // ------------------------------------------------------------------ gather
  //
  // Two walkers step through the same sequence of (tile row t, kernel row ky,
  // kernel column kx): the ISSUER on the bus side, which skips out-of-bounds
  // positions and hands each in-bounds one to the read engine as a run of
  // C/2 beats; and the WRITER on the RAM side, which consumes the beats in
  // order and inserts C/2 zero words for the out-of-bounds positions. Both
  // derive "in bounds" from the same registers, so they agree.
  //
  //   iy = oy*stride + ky - pad,  ix = ox*stride + kx - pad
  //   in bounds  <=>  0 <= iy < h  and  0 <= ix < w
  //   address    =    G_ADDR + ((iy*w + ix) * C) * 2
  //
  // Products oy*stride and ox*stride are kept incrementally.

  assign g_cwords = g_c_q >> 1;
  // Reuse needs stride 1 and one chunk holding all k*k positions from
  // (0, 0); then tile row t's tap (ky, kx) is row t-1's (ky, kx+1),
  // zeros included, whenever both pixels are on one output row.
  assign g_reuse_ok = greuse_q & (g_stride_q == 4'd1) & (g_k_q >= 4'd2)
                    & (g_ky0_q == '0) & (g_kx0_q == '0)
                    & (g_kpos_q == 8'(g_k_q) * 8'(g_k_q));

  // ---- issuer
  typedef enum logic [1:0] { GI_IDLE, GI_SCAN, GI_CALC, GI_LOAD } gi_e;
  gi_e gi_q;
  logic [NRW-1:0] gi_t_q;
  logic [15:0]    gi_oy_q, gi_ox_q, gi_oys_q, gi_oxs_q;   // pixel, and pixel*stride
  logic [3:0]     gi_ky_q, gi_kx_q;
  logic [7:0]     gi_pos_q;
  logic signed [17:0] gi_iy, gi_ix;
  logic           gi_inb;
  logic [31:0]    gi_pix_q;
  logic           gi_step, gi_last_pos, gi_last_row;

  assign gi_iy  = $signed({2'b0, gi_oys_q}) + $signed({14'b0, gi_ky_q}) - $signed({14'b0, g_pad_q});
  assign gi_ix  = $signed({2'b0, gi_oxs_q}) + $signed({14'b0, gi_kx_q}) - $signed({14'b0, g_pad_q});
  assign gi_inb = (gi_iy >= 0) & (gi_iy < $signed({2'b0, g_h_q}))
                & (gi_ix >= 0) & (gi_ix < $signed({2'b0, g_w_q}));

  assign gi_last_pos = (gi_pos_q == g_kpos_q - 1'b1);
  assign gi_last_row = (gi_t_q == n_rows_q - 1'b1);
  // Hand the computed run to the read engine once the previous run has been
  // fully issued (the main always_ff loads rd_addr_q/rd_left_q on this).
  assign gi_handover = (gi_q == GI_LOAD) & (rd_left_q == 32'd0) & (state_q == ST_LOAD_A);
  // Advance one kernel position: after skipping an out-of-bounds one, or
  // after handing an in-bounds one over.
  logic gi_reuse;   // this position is copied by the writer, not read
  assign gi_reuse = g_reuse_ok & (gi_t_q != '0) & (gi_ox_q != '0)
                  & (gi_kx_q != g_k_q - 1'b1);
  assign gi_step = ((gi_q == GI_SCAN) & (~gi_inb | gi_reuse)) | gi_handover;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      gi_q <= GI_IDLE;
      gi_t_q <= '0; gi_oy_q <= '0; gi_ox_q <= '0; gi_oys_q <= '0; gi_oxs_q <= '0;
      gi_ky_q <= '0; gi_kx_q <= '0; gi_pos_q <= '0;
    end else if (state_q == ST_IDLE && start_strobe && start_gather && !start_requant
                 && !start_ln) begin
      gi_q     <= GI_SCAN;
      gi_t_q   <= '0;
      gi_oy_q  <= reg2hw.g_start.q[31:16];
      gi_ox_q  <= reg2hw.g_start.q[15:0];
      gi_oys_q <= reg2hw.g_start.q[31:16] * 16'(reg2hw.g_conv.q[7:4]);
      gi_oxs_q <= reg2hw.g_start.q[15:0]  * 16'(reg2hw.g_conv.q[7:4]);
      gi_ky_q  <= reg2hw.g_conv.q[15:12];
      gi_kx_q  <= reg2hw.g_conv.q[19:16];
      gi_pos_q <= '0;
    end else begin
      if (gi_q == GI_SCAN && gi_inb && !gi_reuse) gi_q <= GI_CALC;
      if (gi_q == GI_CALC)           gi_q <= GI_LOAD;
      if (gi_step) begin
        gi_q <= GI_SCAN;
        if (gi_last_pos) begin
          gi_pos_q <= '0;
          gi_ky_q  <= g_ky0_q;
          gi_kx_q  <= g_kx0_q;
          if (gi_last_row) begin
            gi_q <= GI_IDLE;
          end else begin
            gi_t_q <= gi_t_q + 1'b1;
            if (gi_ox_q == g_ow_q - 1'b1) begin
              gi_ox_q  <= '0;
              gi_oxs_q <= '0;
              gi_oy_q  <= gi_oy_q + 1'b1;
              gi_oys_q <= gi_oys_q + 16'(g_stride_q);
            end else begin
              gi_ox_q  <= gi_ox_q + 1'b1;
              gi_oxs_q <= gi_oxs_q + 16'(g_stride_q);
            end
          end
        end else begin
          gi_pos_q <= gi_pos_q + 1'b1;
          if (gi_kx_q == g_k_q - 1'b1) begin
            gi_kx_q <= '0;
            gi_ky_q <= gi_ky_q + 1'b1;
          end else begin
            gi_kx_q <= gi_kx_q + 1'b1;
          end
        end
      end
    end
  end

  // Address arithmetic for the run, with no reset. It is written in
  // SCAN/CALC before it is read in LOAD, so it never holds a stale value
  // when used. No reset also keeps this multiply mapped onto a DSP.
  always_ff @(posedge clk_i) begin
    if (gi_q == GI_SCAN) gi_pix_q  <= 32'(gi_iy) * 32'(g_w_q) + 32'(gi_ix);
    // G_PITCH: a job may read a range of the pixel's channels
    if (gi_q == GI_CALC) gi_addr_q <= g_addr_q + gi_pix_q * 32'(g_pitch_q) * 32'd2;
  end

  // ---- writer
  logic [NRW-1:0] gw_t_q;
  logic [15:0]    gw_oys_q, gw_oxs_q, gw_ox_q;
  logic [3:0]     gw_ky_q, gw_kx_q;
  logic [7:0]     gw_pos_q;
  logic [15:0]    gw_cw_q;                 // word within the position
  logic signed [17:0] gw_iy, gw_ix;

  assign gw_iy  = $signed({2'b0, gw_oys_q}) + $signed({14'b0, gw_ky_q}) - $signed({14'b0, g_pad_q});
  assign gw_ix  = $signed({2'b0, gw_oxs_q}) + $signed({14'b0, gw_kx_q}) - $signed({14'b0, g_pad_q});
  assign gw_inb = (gw_iy >= 0) & (gw_iy < $signed({2'b0, g_h_q}))
                & (gw_ix >= 0) & (gw_ix < $signed({2'b0, g_w_q}));
  assign gw_reuse = g_reuse_ok & (gw_t_q != '0) & (gw_ox_q != '0)
                  & (gw_kx_q != g_k_q - 1'b1);

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      gw_t_q <= '0; gw_oys_q <= '0; gw_oxs_q <= '0; gw_ox_q <= '0;
      gw_ky_q <= '0; gw_kx_q <= '0; gw_pos_q <= '0; gw_cw_q <= '0;
    end else if (state_q == ST_IDLE && start_strobe && start_gather && !start_requant
                 && !start_ln) begin
      gw_t_q   <= '0;
      gw_ox_q  <= reg2hw.g_start.q[15:0];
      gw_oys_q <= reg2hw.g_start.q[31:16] * 16'(reg2hw.g_conv.q[7:4]);
      gw_oxs_q <= reg2hw.g_start.q[15:0]  * 16'(reg2hw.g_conv.q[7:4]);
      gw_ky_q  <= reg2hw.g_conv.q[15:12];
      gw_kx_q  <= reg2hw.g_conv.q[19:16];
      gw_pos_q <= '0;
      gw_cw_q  <= '0;
    end else if (state_q == ST_LOAD_A && gather_q && ld_valid) begin
      if (gw_cw_q == g_cwords - 1'b1) begin
        gw_cw_q <= '0;
        if (gw_pos_q == g_kpos_q - 1'b1) begin
          gw_pos_q <= '0;
          gw_ky_q  <= g_ky0_q;
          gw_kx_q  <= g_kx0_q;
          gw_t_q   <= gw_t_q + 1'b1;
          if (gw_ox_q == g_ow_q - 1'b1) begin
            gw_ox_q  <= '0;
            gw_oxs_q <= '0;
            gw_oys_q <= gw_oys_q + 16'(g_stride_q);
          end else begin
            gw_ox_q  <= gw_ox_q + 1'b1;
            gw_oxs_q <= gw_oxs_q + 16'(g_stride_q);
          end
        end else begin
          gw_pos_q <= gw_pos_q + 1'b1;
          if (gw_kx_q == g_k_q - 1'b1) begin
            gw_kx_q <= '0;
            gw_ky_q <= gw_ky_q + 1'b1;
          end else begin
            gw_kx_q <= gw_kx_q + 1'b1;
          end
        end
      end else begin
        gw_cw_q <= gw_cw_q + 1'b1;
      end
    end
  end
