// Included by student_gemm.sv inside module student_gemm.
// LayerNorm job.
// This file is not a module. It uses the signals of student_gemm.

  // -------------------------------------------------------------- LayerNorm
  //
  // CTRL.ln, phase A: token parameters in the parameter RAM (RQ_LOAD_P),
  // gamma and beta in four LUT RAMs, even and odd channels (LN_LOAD_G,
  // LN_LOAD_B), the tile holds N_ROWS tokens of K_LEN channels (ST_LOAD_A).
  // LN_P1 walks the tile channel pair by channel pair (word w outer, token t
  // inner) and writes zq = sat14(round(x * mult_t / 2^sh_t) + bias_t) back
  // in place. At each pair's last token the pair's extremes go to the Y
  // unit: y = ((z * (gamma_c * ZS)) >>> 31) + beta_c at z = lo and hi, and
  // LN_YMAX keeps the largest |y|. The next pair starts when the pipeline
  // and the Y unit are idle (about 15 cycles per pair).
  //
  // CTRL.ln | CTRL.lnb, phase B (the tile, the LUT RAMs and N_ROWS, K_LEN
  // as phase A left them): LN_PAR makes G_c = mulh(gamma_c << 12, FM) >>> rr
  // and B_c = (mulh(beta_c, INVM) + 2^(bsr-1)) >>> bsr in place, then LN_P2
  // walks the tile token by token (w inner) and writes
  // out[t][c] = sat14(round(zq * G_c / 2^shift) + B_c), two channels per
  // word, at C_ADDR + t*C_STRIDE + 4w, through the output FIFO.
  //
  // The element pipeline has two lanes (channels 2w and 2w+1):
  //   L0 issue: tile word w, parameter RAM (token) / LUT RAMs (pair w)
  //   L1 the tile word and the parameters arrive
  //   L2 the token's word selected, operands registered
  //   L3 products (DSP), L4 registered again
  //   L5 + rounding constant, L6 arithmetic shift
  //   L7 + bias, saturated to 14 bits; then written back (A) or queued (B)
  logic [24:0]    ln_zs_q;
  logic [31:0]    ln_fm_q, ln_invm_q;
  logic [5:0]     ln_shift_q;
  logic [4:0]     ln_rr_q, ln_bsr_q;
  always_ff @(posedge clk_i) begin
    if (state_q == ST_IDLE && start_strobe) begin
      ln_zs_q    <= reg2hw.ln_zs.q[24:0];
      ln_fm_q    <= reg2hw.ln_fm.q;
      ln_invm_q  <= reg2hw.ln_invm.q;
      ln_shift_q <= reg2hw.ln_sh.q[5:0];
      ln_rr_q    <= reg2hw.ln_sh.q[12:8];
      ln_bsr_q   <= reg2hw.ln_sh.q[20:16];
    end
  end

  // gamma / beta, then G / B: 1024 words each, in LUTs
  (* ram_style = "distributed" *) logic [31:0] ln_ge [KWORDS];
  (* ram_style = "distributed" *) logic [31:0] ln_go [KWORDS];
  (* ram_style = "distributed" *) logic [31:0] ln_be [KWORDS];
  (* ram_style = "distributed" *) logic [31:0] ln_bo [KWORDS];
  logic [AW-1:0]  ln_raddr, ln_waddr;
  logic [31:0]    ln_wdata;
  logic [3:0]     ln_we;                 // ge, go, be, bo
  logic [31:0]    ln_ge_rd, ln_go_rd, ln_be_rd, ln_bo_rd;
  logic [AW-1:0]  ly_w_q, par_w_q;
  logic           par_v4;
  logic [1:0]     par_j4;
  logic [AW-1:0]  par_w4;
  logic [31:0]    par_res4;
  assign ln_raddr = (state_q == LN_P1) ? ly_w_q : (state_q == LN_PAR) ? par_w_q : ln_w_q;
  assign ln_ge_rd = ln_ge[ln_raddr];
  assign ln_go_rd = ln_go[ln_raddr];
  assign ln_be_rd = ln_be[ln_raddr];
  assign ln_bo_rd = ln_bo[ln_raddr];
  assign ln_ld_done = (state_q == LN_LOAD_G || state_q == LN_LOAD_B) & rd_valid
                    & (ln_cnt_q == 12'(k_len_q - 1'b1));
  always_comb begin
    ln_we    = '0;
    ln_waddr = AW'(ln_cnt_q >> 1);
    ln_wdata = rd_data;
    if (state_q == LN_LOAD_G && rd_valid) ln_we[ln_cnt_q[0]] = 1'b1;
    if (state_q == LN_LOAD_B && rd_valid) ln_we[2 + ln_cnt_q[0]] = 1'b1;
    if (par_v4) begin
      ln_waddr = par_w4;
      ln_wdata = par_res4;
      ln_we[par_j4] = 1'b1;
    end
  end
  always_ff @(posedge clk_i) begin
    if (ln_we[0]) ln_ge[ln_waddr] <= ln_wdata;
    if (ln_we[1]) ln_go[ln_waddr] <= ln_wdata;
    if (ln_we[2]) ln_be[ln_waddr] <= ln_wdata;
    if (ln_we[3]) ln_bo[ln_waddr] <= ln_wdata;
  end

  // ---- element pipeline
  logic           ln_all_q;                // every element has been issued
  logic           ln_v1, ln_v2, ln_v3, ln_v4, ln_v5, ln_v6;
  logic           ln_pipe_busy;
  assign ln_pipe_busy = ln_v1 | ln_v2 | ln_v3 | ln_v4 | ln_v5 | ln_v6 | ln_v7;
  assign ln_issue = ~ln_all_q & (
        ((state_q == LN_P1) & ~((ln_t_q == '0) & (ln_pipe_busy | ly_busy)))
      | ((state_q == LN_P2)
         & (rq_fifo_cnt_q < ($clog2(RQ_FIFO_D)+1)'(RQ_FIFO_D - 12))));
  // No reset: ln_w_q and ln_t_q address block RAMs (DRC REQP-1840); every
  // state other than the two passes clears them, and ST_IDLE comes first.
  always_ff @(posedge clk_i) begin
    if (state_q != LN_P1 && state_q != LN_P2) begin
      ln_w_q <= '0; ln_t_q <= '0; ln_all_q <= 1'b0;
    end else if (ln_issue) begin
      if (state_q == LN_P1) begin            // token inner
        if (ln_t_q == n_rows_q - 1'b1) begin
          ln_t_q <= '0;
          if (ln_w_q == k_words - 1'b1) ln_all_q <= 1'b1;
          else                          ln_w_q   <= ln_w_q + 1'b1;
        end else begin
          ln_t_q <= ln_t_q + 1'b1;
        end
      end else begin                          // pair inner
        if (ln_w_q == k_words - 1'b1) begin
          ln_w_q <= '0;
          if (ln_t_q == n_rows_q - 1'b1) ln_all_q <= 1'b1;
          else                           ln_t_q   <= ln_t_q + 1'b1;
        end else begin
          ln_w_q <= ln_w_q + 1'b1;
        end
      end
    end
  end

  logic [RW-1:0]  ln_t1, ln_t2, ln_t3, ln_t4, ln_t5, ln_t6;
  logic [AW-1:0]  ln_w1, ln_w2, ln_w3, ln_w4, ln_w5, ln_w6;
  logic           ln_p2_1, ln_p2_2, ln_p2_3, ln_p2_4, ln_p2_5, ln_p2_6;
  logic           ln_f1, ln_f2, ln_f3, ln_f4, ln_f5, ln_f6, ln_f7;   // first token of the pair
  logic           ln_l1, ln_l2, ln_l3, ln_l4, ln_l5, ln_l6, ln_l7;   // last token of the pair
  logic           ln_e1, ln_e2, ln_e3, ln_e4, ln_e5, ln_e6, ln_e7;   // last word of the row (B)
  logic signed [31:0] ln_ge1, ln_go1, ln_be1, ln_bo1;
  logic signed [15:0] ln_xe2, ln_xo2;
  logic signed [31:0] ln_me2, ln_mo2, ln_bie2, ln_bio2, ln_bie3, ln_bio3, ln_bie4, ln_bio4;
  logic signed [31:0] ln_bie5, ln_bio5, ln_bie6, ln_bio6;
  logic [5:0]         ln_sh2, ln_sh3, ln_sh4, ln_sh5;
  (* use_dsp = "yes" *) logic signed [47:0] ln_pe3, ln_po3, ln_pe4, ln_po4;
  logic signed [63:0] ln_re5, ln_ro5, ln_se6, ln_so6;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      ln_v1 <= 1'b0; ln_v2 <= 1'b0; ln_v3 <= 1'b0; ln_v4 <= 1'b0;
      ln_v5 <= 1'b0; ln_v6 <= 1'b0; ln_v7 <= 1'b0;
    end else begin
      ln_v1 <= ln_issue;
      ln_v2 <= ln_v1; ln_v3 <= ln_v2; ln_v4 <= ln_v3; ln_v5 <= ln_v4; ln_v6 <= ln_v5; ln_v7 <= ln_v6;
    end
  end
  always_ff @(posedge clk_i) begin
    // L1: the tile word (a_q) and the parameters arrive
    ln_t1   <= ln_t_q[RW-1:0];
    ln_w1   <= ln_w_q;
    ln_p2_1 <= (state_q == LN_P2);
    ln_f1   <= (ln_t_q == '0);
    ln_l1   <= (ln_t_q == n_rows_q - 1'b1);
    ln_e1   <= (ln_w_q == k_words - 1'b1);
    ln_ge1  <= ln_ge_rd;  ln_go1 <= ln_go_rd;  ln_be1 <= ln_be_rd;  ln_bo1 <= ln_bo_rd;
    // L2: the token's word, the lane operands
    ln_xe2  <= $signed(a_q[ln_t1][15:0]);
    ln_xo2  <= $signed(a_q[ln_t1][31:16]);
    ln_me2  <= ln_p2_1 ? ln_ge1 : rq_mult1;
    ln_mo2  <= ln_p2_1 ? ln_go1 : rq_mult1;
    ln_sh2  <= ln_p2_1 ? ln_shift_q : rq_sh1;
    ln_bie2 <= ln_p2_1 ? ln_be1 : rq_bias1;
    ln_bio2 <= ln_p2_1 ? ln_bo1 : rq_bias1;
    ln_t2 <= ln_t1; ln_w2 <= ln_w1; ln_p2_2 <= ln_p2_1; ln_f2 <= ln_f1; ln_l2 <= ln_l1; ln_e2 <= ln_e1;
    // L3: products
    ln_pe3  <= ln_xe2 * ln_me2;
    ln_po3  <= ln_xo2 * ln_mo2;
    ln_sh3  <= ln_sh2;  ln_bie3 <= ln_bie2;  ln_bio3 <= ln_bio2;
    ln_t3 <= ln_t2; ln_w3 <= ln_w2; ln_p2_3 <= ln_p2_2; ln_f3 <= ln_f2; ln_l3 <= ln_l2; ln_e3 <= ln_e2;
    // L4: the DSP output register
    ln_pe4  <= ln_pe3;
    ln_po4  <= ln_po3;
    ln_sh4  <= ln_sh3;  ln_bie4 <= ln_bie3;  ln_bio4 <= ln_bio3;
    ln_t4 <= ln_t3; ln_w4 <= ln_w3; ln_p2_4 <= ln_p2_3; ln_f4 <= ln_f3; ln_l4 <= ln_l3; ln_e4 <= ln_e3;
    // L5: rounding
    ln_re5  <= 64'(ln_pe4) + ((ln_sh4 != 6'd0) ? (64'sd1 <<< (ln_sh4 - 6'd1)) : 64'sd0);
    ln_ro5  <= 64'(ln_po4) + ((ln_sh4 != 6'd0) ? (64'sd1 <<< (ln_sh4 - 6'd1)) : 64'sd0);
    ln_sh5  <= ln_sh4;  ln_bie5 <= ln_bie4;  ln_bio5 <= ln_bio4;
    ln_t5 <= ln_t4; ln_w5 <= ln_w4; ln_p2_5 <= ln_p2_4; ln_f5 <= ln_f4; ln_l5 <= ln_l4; ln_e5 <= ln_e4;
    // L6: shift
    ln_se6  <= ln_re5 >>> ln_sh5;
    ln_so6  <= ln_ro5 >>> ln_sh5;
    ln_bie6 <= ln_bie5;  ln_bio6 <= ln_bio5;
    ln_t6 <= ln_t5; ln_w6 <= ln_w5; ln_p2_6 <= ln_p2_5; ln_f6 <= ln_f5; ln_l6 <= ln_l5; ln_e6 <= ln_e5;
    // L7: bias, 14-bit saturation (as the requantisation's q6)
    begin
      logic signed [32:0] se, so;
      se = 33'($signed(ln_se6[31:0])) + 33'(ln_bie6);
      so = 33'($signed(ln_so6[31:0])) + 33'(ln_bio6);
      ln_ve7 <= (se > 33'sd8191) ? 32'sd8191 : (se < -33'sd8191) ? -32'sd8191 : 32'(se);
      ln_vo7 <= (so > 33'sd8191) ? 32'sd8191 : (so < -33'sd8191) ? -32'sd8191 : 32'(so);
    end
    ln_t7 <= ln_t6; ln_w7 <= ln_w6; ln_p2_7 <= ln_p2_6; ln_f7 <= ln_f6; ln_l7 <= ln_l6; ln_e7 <= ln_e6;
  end

  // ---- phase A: channel extremes of zq, and the Y unit
  logic signed [15:0] ln_loe_q, ln_hie_q, ln_loo_q, ln_hio_q;
  logic signed [15:0] ly_z_q [4];          // lo_e, hi_e, lo_o, hi_o of pair ly_w_q
  logic               ly_go_q;             // a pair is waiting for the Y unit
  logic [2:0]         ly_j_q;              // product being issued, 4 = none
  logic               ly_v1, ly_v2, ly_v3, ly_v4, ly_v5, ly_v6;
  logic signed [15:0] ly_z1, ly_z2, ly_z3;
  logic signed [31:0] ly_g1, ly_b1, ly_b2, ly_b3, ly_b4, ly_b5;
  (* use_dsp = "yes" *) logic signed [57:0] ly_G2, ly_G3;
  (* use_dsp = "yes" *) logic signed [73:0] ly_p4, ly_p5;
  logic signed [63:0] ly_y6;
  logic [63:0]        ly_max_q;
  assign ly_busy = ly_go_q | (ly_j_q != 3'd4) | ly_v1 | ly_v2 | ly_v3 | ly_v4 | ly_v5 | ly_v6;
  always_ff @(posedge clk_i) begin
    if (ln_wb) begin
      logic signed [15:0] ve, vo;
      ve = ln_ve7[15:0];
      vo = ln_vo7[15:0];
      ln_loe_q <= (ln_f7 || ve < ln_loe_q) ? ve : ln_loe_q;
      ln_hie_q <= (ln_f7 || ve > ln_hie_q) ? ve : ln_hie_q;
      ln_loo_q <= (ln_f7 || vo < ln_loo_q) ? vo : ln_loo_q;
      ln_hio_q <= (ln_f7 || vo > ln_hio_q) ? vo : ln_hio_q;
      if (ln_l7) begin
        ly_z_q[0] <= (ln_f7 || ve < ln_loe_q) ? ve : ln_loe_q;
        ly_z_q[1] <= (ln_f7 || ve > ln_hie_q) ? ve : ln_hie_q;
        ly_z_q[2] <= (ln_f7 || vo < ln_loo_q) ? vo : ln_loo_q;
        ly_z_q[3] <= (ln_f7 || vo > ln_hio_q) ? vo : ln_hio_q;
        ly_w_q    <= ln_w7;
      end
    end
    // Y1: operands (the LUT RAMs are read at ly_w_q)
    ly_z1 <= ly_z_q[ly_j_q[1:0]];
    ly_g1 <= ly_j_q[1] ? ln_go_rd : ln_ge_rd;
    ly_b1 <= ly_j_q[1] ? ln_bo_rd : ln_be_rd;
    // Y2, Y3: G = gamma * ZS, registered twice
    ly_G2 <= ly_g1 * $signed({1'b0, ln_zs_q});
    ly_G3 <= ly_G2;
    ly_z2 <= ly_z1;  ly_z3 <= ly_z2;
    ly_b2 <= ly_b1;  ly_b3 <= ly_b2;  ly_b4 <= ly_b3;  ly_b5 <= ly_b4;
    // Y4, Y5: z * G, registered twice
    ly_p4 <= ly_z3 * ly_G3;
    ly_p5 <= ly_p4;
    // Y6: y
    ly_y6 <= 64'(ly_p5 >>> 31) + 64'(ly_b5);
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      ly_go_q <= 1'b0;
      ly_j_q  <= 3'd4;
      ly_v1 <= 1'b0; ly_v2 <= 1'b0; ly_v3 <= 1'b0; ly_v4 <= 1'b0; ly_v5 <= 1'b0; ly_v6 <= 1'b0;
      ly_max_q <= '0;
    end else begin
      if (ln_wb && ln_l7) ly_go_q <= 1'b1;
      if (ly_go_q && ly_j_q == 3'd4) begin
        ly_go_q <= 1'b0;
        ly_j_q  <= 3'd0;
      end else if (ly_j_q != 3'd4) begin
        ly_j_q  <= ly_j_q + 1'b1;
      end
      ly_v1 <= (ly_j_q != 3'd4);
      ly_v2 <= ly_v1; ly_v3 <= ly_v2; ly_v4 <= ly_v3; ly_v5 <= ly_v4; ly_v6 <= ly_v5;
      if (state_q == ST_IDLE && start_strobe && start_ln && !start_lnb) begin
        ly_max_q <= '0;
      end else if (ly_v6) begin
        logic [63:0] ay;
        ay = (ly_y6 < 0) ? 64'(-ly_y6) : 64'(ly_y6);
        if (ay > ly_max_q) ly_max_q <= ay;
      end
    end
  end
  assign hw2reg.ln_ymax_lo.d = ly_max_q[31:0];
  assign hw2reg.ln_ymax_hi.d = ly_max_q[63:32];
  assign ln_p1_done = (state_q == LN_P1) & ln_all_q & ~ln_pipe_busy & ~ly_busy;

  // ---- phase B: channel multipliers and biases (LN_PAR), one product per
  // cycle: j = 0, 1 G of the even / odd channel, j = 2, 3 B
  logic               par_all_q;
  logic [1:0]         par_j_q;
  logic               par_v1, par_v2, par_v3;
  logic [1:0]         par_j1, par_j2, par_j3;
  logic [AW-1:0]      par_w1, par_w2, par_w3;
  logic signed [31:0] par_a1, par_m1;
  (* use_dsp = "yes" *) logic signed [63:0] par_p2, par_p3;
  assign par_busy = par_v1 | par_v2 | par_v3 | par_v4;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      par_w_q <= '0; par_j_q <= '0; par_all_q <= 1'b0;
      par_v1 <= 1'b0; par_v2 <= 1'b0; par_v3 <= 1'b0; par_v4 <= 1'b0;
    end else begin
      if (state_q != LN_PAR) begin
        par_w_q <= '0; par_j_q <= '0; par_all_q <= 1'b0;
      end else if (!par_all_q) begin
        par_j_q <= par_j_q + 1'b1;
        if (par_j_q == 2'd3) begin
          if (par_w_q == k_words - 1'b1) par_all_q <= 1'b1;
          else                           par_w_q   <= par_w_q + 1'b1;
        end
      end
      par_v1 <= (state_q == LN_PAR) & ~par_all_q;
      par_v2 <= par_v1; par_v3 <= par_v2; par_v4 <= par_v3;
    end
  end
  always_ff @(posedge clk_i) begin
    // PA1: operands
    unique case (par_j_q)
      2'd0:    par_a1 <= ln_ge_rd << 12;
      2'd1:    par_a1 <= ln_go_rd << 12;
      2'd2:    par_a1 <= ln_be_rd;
      default: par_a1 <= ln_bo_rd;
    endcase
    par_m1 <= par_j_q[1] ? ln_invm_q : ln_fm_q;
    par_j1 <= par_j_q;  par_w1 <= par_w_q;
    // PA2, PA3: the product, registered twice
    par_p2 <= par_a1 * par_m1;
    par_p3 <= par_p2;
    par_j2 <= par_j1;  par_w2 <= par_w1;
    par_j3 <= par_j2;  par_w3 <= par_w2;
    // PA4: mulh, then the shift (and rounding for B)
    begin
      logic signed [63:0] h;
      h = par_p3 >>> 32;
      par_res4 <= !par_j3[1] ? 32'(h >>> ln_rr_q)
                             : 32'((h + (64'sd1 <<< (ln_bsr_q - 5'd1))) >>> ln_bsr_q);
    end
    par_j4 <= par_j3;  par_w4 <= par_w3;
  end
  assign ln_par_done = (state_q == LN_PAR) & par_all_q & ~par_busy;

  // ---- phase B: output addresses, in the order the words are queued
  logic [31:0] ln_orow_q;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      ln_optr_q <= '0;
      ln_orow_q <= '0;
    end else if (state_q != LN_P2) begin
      ln_optr_q <= c_ptr_q;
      ln_orow_q <= c_ptr_q;
    end else if (ln_push) begin
      if (ln_e7) begin
        ln_optr_q <= ln_orow_q + c_stride_q;
        ln_orow_q <= ln_orow_q + c_stride_q;
      end else begin
        ln_optr_q <= ln_optr_q + 32'd4;
      end
    end
  end
  assign ln_p2_done = (state_q == LN_P2) & ln_all_q & ~ln_pipe_busy & (rq_fifo_cnt_q == '0);
