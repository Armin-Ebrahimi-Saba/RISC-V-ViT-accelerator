// Included by student_gemm.sv inside module student_gemm.
// Range table and parameter unit.
// This file is not a module. It uses the signals of student_gemm.

  // ------------------------------------------------------------ range table
  //
  // S and B hold each weight row's scale and bias mantissa at the common
  // exponents (CTRL.rng_load). The GEMM's range unit (CTRL.rng) and the
  // requantisation's parameter unit (CTRL.dpar) read them.
  localparam int unsigned RNGD = 2048;                 // weight rows
  (* ram_style = "distributed" *) logic [31:0] rng_S [RNGD];
  (* ram_style = "distributed" *) logic [31:0] rng_B [RNGD];
  logic signed [15:0] rng_es_q, rng_eb_q;
  logic signed [31:0] rng_beta_m_q;
  logic [4:0]         rng_beta_sh_q;
  logic signed [31:0] dp_fk_q, dp_gb_q;
  logic [4:0]         dp_r_q, dp_k_q;
  logic               dp_nob_q;
  logic [10:0]        dp_m0_q;
  always_ff @(posedge clk_i) begin
    if (state_q == ST_IDLE && start_strobe) begin
      if (start_rng & start_rng_load) begin
        rng_es_q <= reg2hw.rng_e.q[15:0];
        rng_eb_q <= reg2hw.rng_e.q[31:16];
      end
      rng_beta_m_q  <= reg2hw.rng_beta_m.q;
      rng_beta_sh_q <= reg2hw.rng_beta_sh.q[4:0];
      dp_fk_q    <= reg2hw.dp_fk.q;
      dp_gb_q    <= reg2hw.dp_gb.q;
      dp_shift_q <= reg2hw.dp_sh.q[5:0];
      dp_r_q     <= reg2hw.dp_sh.q[12:8];
      dp_k_q     <= reg2hw.dp_sh.q[20:16];
      dp_nob_q   <= reg2hw.dp_sh.q[24];
      dp_m0_q    <= reg2hw.dp_m0.q[10:0];
    end
  end

  // table load: word 2i is row i's m, word 2i+1 its sh
  logic signed [31:0] rng_mtmp_q;
  logic signed [31:0] rng_d;               // sh - e
  logic signed [31:0] rng_al;              // the aligned mantissa
  assign rng_ld_done = (state_q == RNG_LOAD_S || state_q == RNG_LOAD_B) & rd_valid
                     & (rng_cnt_q == 13'(m_len_q) * 13'd2 - 1'b1);
  assign rng_d  = $signed(rd_data) - ((state_q == RNG_LOAD_S) ? 32'(rng_es_q) : 32'(rng_eb_q));
  assign rng_al = (rng_d > 32'sd31) ? (rng_mtmp_q < 0 ? -32'sd1 : 32'sd0)
                : (rng_d < 32'sd0)  ? 32'sd0
                                    : (rng_mtmp_q >>> rng_d[4:0]);
  always_ff @(posedge clk_i) begin
    if ((state_q == RNG_LOAD_S || state_q == RNG_LOAD_B) && rd_valid && !rng_cnt_q[0])
      rng_mtmp_q <= $signed(rd_data);
    if (state_q == RNG_LOAD_S && rd_valid && rng_cnt_q[0]) rng_S[rng_cnt_q[11:1]] <= rng_al;
    if (state_q == RNG_LOAD_B && rd_valid && rng_cnt_q[0]) rng_B[rng_cnt_q[11:1]] <= rng_al;
  end

  // one read port per table: the range unit (weight row m_q), or RQ_DPAR
  logic [10:0]        rng_raddr;
  logic signed [31:0] rng_S_rd, rng_B_rd;
  logic [AW-1:0]      dp_i_q;
  assign rng_raddr = (state_q == RQ_DPAR) ? 11'(dp_m0_q + 11'(dp_i_q)) : dm_q[10:0];
  assign rng_S_rd  = rng_S[rng_raddr];
  assign rng_B_rd  = rng_hasb_q ? rng_B[rng_raddr] : 32'sd0;

  // ---- the range unit: one row per cycle at most
  //   G1 the row's max, min and table entries   G2, G3 products (DSP)
  //   G4 mulh, bias shift   G5 sums   G6 RNG_VMAX, RNG_VMIN
  logic               rng_v1, rng_v2, rng_v3, rng_v4, rng_v5;
  logic signed [31:0] rng_mx1, rng_mn1, rng_s1, rng_b1;
  (* use_dsp = "yes" *) logic signed [63:0] rng_pb2, rng_ph2, rng_pl2, rng_pb3, rng_ph3, rng_pl3;
  logic signed [31:0] rng_bv4, rng_hh4, rng_ll4;
  logic signed [63:0] rng_hv5, rng_lv5;
  logic signed [63:0] rng_vmax_q, rng_vmin_q;
  assign rng_busy = rng_v1 | rng_v2 | rng_v3 | rng_v4 | rng_v5;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rng_v1 <= 1'b0; rng_v2 <= 1'b0; rng_v3 <= 1'b0; rng_v4 <= 1'b0; rng_v5 <= 1'b0;
      rng_vmax_q <= '0; rng_vmin_q <= '0;
    end else begin
      rng_v1 <= rng_q & dr_act_q & (t_q == n_wr);
      rng_v2 <= rng_v1; rng_v3 <= rng_v2; rng_v4 <= rng_v3; rng_v5 <= rng_v4;
      if (state_q == ST_IDLE && start_strobe && start_rng && start_rng_load
          && !start_requant && !start_ln && !start_lerp) begin
        rng_vmax_q <= '0;
        rng_vmin_q <= '0;
      end else if (rng_v5) begin
        if (rng_hv5 > rng_vmax_q) rng_vmax_q <= rng_hv5;
        if (rng_lv5 < rng_vmin_q) rng_vmin_q <= rng_lv5;
      end
    end
  end
  always_ff @(posedge clk_i) begin
    rng_mx1 <= acc_max_q;
    rng_mn1 <= acc_min_q;
    rng_s1  <= rng_S_rd;
    rng_b1  <= rng_B_rd;
    rng_pb2 <= rng_b1 * rng_beta_m_q;
    rng_ph2 <= rng_mx1 * rng_s1;
    rng_pl2 <= rng_mn1 * rng_s1;
    rng_pb3 <= rng_pb2;  rng_ph3 <= rng_ph2;  rng_pl3 <= rng_pl2;
    rng_bv4 <= 32'(rng_pb3 >>> 32) >>> rng_beta_sh_q;
    rng_hh4 <= 32'(rng_ph3 >>> 32);
    rng_ll4 <= 32'(rng_pl3 >>> 32);
    rng_hv5 <= 64'(rng_hh4) + 64'(rng_bv4);
    rng_lv5 <= 64'(rng_ll4) + 64'(rng_bv4);
  end
  assign hw2reg.rng_vmax_lo.d = rng_vmax_q[31:0];
  assign hw2reg.rng_vmax_hi.d = rng_vmax_q[63:32];
  assign hw2reg.rng_vmin_lo.d = rng_vmin_q[31:0];
  assign hw2reg.rng_vmin_hi.d = rng_vmin_q[63:32];

  // ---- the parameter unit (RQ_DPAR): one row per cycle
  //   D1 table entries   D2, D3 products (DSP)   D4 parameters, written
  logic               dp_all_q, dp_v1, dp_v2, dp_v3;
  logic [AW-1:0]      dp_i1, dp_i2, dp_i3;
  logic signed [31:0] dp_s1, dp_b1;
  (* use_dsp = "yes" *) logic signed [63:0] dp_pm2, dp_pb2, dp_pm3, dp_pb3;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      dp_i_q <= '0; dp_all_q <= 1'b0;
      dp_v1 <= 1'b0; dp_v2 <= 1'b0; dp_v3 <= 1'b0; dp_v4 <= 1'b0;
    end else begin
      if (state_q != RQ_DPAR) begin
        dp_i_q <= '0; dp_all_q <= 1'b0;
      end else if (!dp_all_q) begin
        if (dp_i_q == rq_mlen - 1'b1) dp_all_q <= 1'b1;
        else                          dp_i_q   <= dp_i_q + 1'b1;
      end
      dp_v1 <= (state_q == RQ_DPAR) & ~dp_all_q;
      dp_v2 <= dp_v1; dp_v3 <= dp_v2; dp_v4 <= dp_v3;
    end
  end
  always_ff @(posedge clk_i) begin
    dp_s1  <= rng_S_rd;
    dp_b1  <= rng_B_rd;
    dp_i1  <= dp_i_q;
    dp_pm2 <= dp_s1 * dp_fk_q;
    dp_pb2 <= dp_b1 * dp_gb_q;
    dp_i2  <= dp_i1;
    dp_pm3 <= dp_pm2;
    dp_pb3 <= dp_pb2;
    dp_i3  <= dp_i2;
    dp_mult4 <= 32'(dp_pm3 >>> 32) >>> dp_r_q;
    dp_bias4 <= dp_nob_q ? 32'd0
              : 32'((64'(32'(dp_pb3 >>> 32)) + (64'sd1 <<< (dp_k_q - 5'd1))) >>> dp_k_q);
    dp_i4    <= dp_i3;
  end
  assign dp_done = (state_q == RQ_DPAR) & dp_all_q & ~dp_v1 & ~dp_v2 & ~dp_v3 & ~dp_v4;
