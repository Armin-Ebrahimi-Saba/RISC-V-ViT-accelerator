// Included by student_gemm.sv inside module student_gemm.
// Requantisation job.
// This file is not a module. It uses the signals of student_gemm.

  // ------------------------------------------------------- requantisation
  //
  // Parameter RAM: {mult, shift, bias} per row m of the chunk, filled by
  // RQ_LOAD_P from the read stream. KWORDS entries, matching the tile RAM's
  // words per row, which is what bounds a chunk's M_LEN.
  (* ram_style = "block" *) logic [31:0]    pm_mult [KWORDS];   // per-row multiplier, indexed by output row m
  (* ram_style = "block" *) logic [5:0]     pm_shift[KWORDS];   // per-row right-shift amount
  logic [AW-1:0]  pm_raddr;           // read address: row m, or the token in LN_P1
  logic [NRW-1:0] ln_t_q;             // LN pass: token
  assign rq_pcnt  = nparam_q ? AW'(n_rows_q) : rq_mlen;
  assign pm_raddr = (state_q == LN_P1) ? AW'(ln_t_q) : (state_q == HL_OUT) ? hl_j_q
                  : nparam_q ? AW'(rq_n_q) : rq_m_q;
  (* ram_style = "block" *) logic [31:0]    pm_bias [KWORDS];   // per-row bias, added after the shift

  // Demultiplex the incoming words into the three parameter RAMs, in the
  // order they arrive: mult, shift, bias, for row 0, then row 1, ...
  logic           dp_v4;               // RQ_DPAR: row dp_i4's parameters are ready
  logic [AW-1:0]  dp_i4;
  logic [31:0]    dp_mult4, dp_bias4;
  logic [5:0]     dp_shift_q;
  // One write port per RAM: the table load (one word, one RAM per beat)
  // or the derived parameters (all three at once). With one write port and
  // the registered read below, each RAM is a simple dual-port block RAM.
  logic [AW-1:0] pm_waddr;
  logic [2:0]    pm_we;             // mult, shift, bias
  assign pm_waddr = dp_v4 ? dp_i4 : rq_p_cnt_q;
  assign pm_we    = dp_v4 ? 3'b111
                  : ((state_q == RQ_LOAD_P) && rd_valid) ? 3'(3'b001 << rq_p_sel_q) : 3'b000;
  always_ff @(posedge clk_i) begin
    if (pm_we[0]) pm_mult [pm_waddr] <= dp_v4 ? dp_mult4   : rd_data;
    if (pm_we[1]) pm_shift[pm_waddr] <= dp_v4 ? dp_shift_q : rd_data[5:0];
    if (pm_we[2]) pm_bias [pm_waddr] <= dp_v4 ? dp_bias4   : rd_data;
  end

  // rq_p_done: the last row's bias word has just arrived.
  assign rq_p_done   = (state_q == RQ_LOAD_P) & rd_valid
                     & (rq_p_sel_q == 2'd2) & (rq_p_cnt_q == rq_pcnt - 1'b1);
  // rq_acc_done: the acc chunk's last word (last row, last column) has just arrived.
  assign rq_x_done   = (state_q == RQ_LOAD_X) & rd_valid
                     & (rq_n_q == n_rows_q - 1'b1) & (rq_xw_q == rq_xwords - 1'b1);
  assign rq_acc_done = (state_q == RQ_LOAD_ACC) & acc_valid
                     & (rq_n_q == n_rows_q - (a16_q ? NRW'(2) : NRW'(1))) & (rq_m_q == rq_mlen - 1'b1);

  // Output pipeline. One element per cycle:
  //   q0  RAM read address = m (a_rd_addr), param RAM read address = m
  //   q1  acc = tile RAM row n; mult/shift/bias arrive
  //   q2  64-bit product (DSP)
  //   q3  product registered again (DSP output register)
  //   q4  + rounding constant
  //   q5  arithmetic shift right
  //   q6  + bias, saturate to 14 bits
  //   q7  epilogue, add mode: residual * ADD_MULT_X and value * ADD_MULT_H
  //   q8  products registered again
  //   q9  + rounding constants
  //   q10 arithmetic shifts
  //   q11 sum, saturate to 14 bits (add mode); ReLU; pair with the previous
  //       element. Without CTRL.add the q6 value passes through unchanged.
  // The producer only advances while the small output FIFO has room for
  // everything already in the pipeline.
  localparam int unsigned RQ_STAGES = 13;
  localparam int unsigned RQ_FIFO_D = 32;

  // Naming convention: a signal suffixed N holds the value valid at
  // pipeline stage qN, see the stage table above. It is the same quantity,
  // shifted one register further along each cycle. Only its first
  // appearance is commented below.
  logic               rq_v1, rq_v2, rq_v3, rq_v4, rq_v5, rq_v6;  // "an element is live here"
  logic               rq_last1, rq_last2, rq_last3, rq_last4, rq_last5, rq_last6;  // "this is the very last element"
  logic               rq_odd1, rq_odd2, rq_odd3, rq_odd4, rq_odd5, rq_odd6;  // "this element is the odd (2nd) one of its output pair"
  logic [NRW-1:0]     rq_row1;      // tile-RAM row n this element reads (q1)
  logic signed [31:0] rq_acc1;      // the raw int32 accumulator value read for this element
  logic signed [31:0] rq_mult1, rq_bias1, rq_bias2, rq_bias3, rq_bias4, rq_bias5;  // this row's multiplier / bias, carried alongside
  logic [5:0]         rq_sh1, rq_sh2, rq_sh3, rq_sh4;  // this row's shift amount, carried alongside
  logic signed [63:0] rq_prod2;     // acc * mult (q2, the DSP product)
  logic signed [63:0] rq_prod3;     // rq_prod2 re-registered (keeps the DSP's own output register)
  logic signed [63:0] rq_rnd4;      // rq_prod3 plus the rounding constant (q4)
  logic signed [63:0] rq_shf5;      // rq_rnd4 shifted right by the row's shift amount (q5)
  logic signed [31:0] rq_val6;      // final int16-ish value after bias + saturation (q6)
  logic [15:0]        rq_prev_q;          // even element, waiting for its pair
  logic [31:0]        rq_out_ptr_q;       // address of the next output word
  logic [31:0]        rq_row_ptr_q;       // start of the current output row

  // stage 0 -> 1
  logic rq_last_elem;  // the element about to enter the pipeline (q0) is the very last one
  assign rq_last_elem = (rq_n_q == n_rows_q - 1'b1) & (rq_m_q == rq_mlen - 1'b1);

  // Shifts "an element is live" down the 6-cycle pipeline, one stage per cycle.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rq_v1 <= 1'b0; rq_v2 <= 1'b0; rq_v3 <= 1'b0;
      rq_v4 <= 1'b0; rq_v5 <= 1'b0; rq_v6 <= 1'b0;
    end else begin
      rq_v1 <= rq_adv;
      rq_v2 <= rq_v1; rq_v3 <= rq_v2; rq_v4 <= rq_v3; rq_v5 <= rq_v4; rq_v6 <= rq_v5;
    end
  end
  always_ff @(posedge clk_i) begin
    // q1: the tile RAM and the parameter RAM answer this cycle
    rq_row1   <= rq_n_q;
    rq_odd1   <= rq_m_q[0];
    rq_last1  <= rq_last_elem;
    rq_mult1  <= pm_mult [pm_raddr];
    rq_sh1    <= pm_shift[pm_raddr];
    rq_bias1  <= pm_bias [pm_raddr];
    // q2: product
    rq_prod2  <= $signed(rq_acc1) * $signed(rq_mult1);
    rq_sh2    <= rq_sh1;  rq_bias2 <= rq_bias1;  rq_odd2 <= rq_odd1;  rq_last2 <= rq_last1;
    // q3: register (lets the DSP keep its output register)
    rq_prod3  <= rq_prod2;
    rq_sh3    <= rq_sh2;  rq_bias3 <= rq_bias2;  rq_odd3 <= rq_odd2;  rq_last3 <= rq_last2;
    // q4: rounding
    rq_rnd4   <= rq_prod3 + ((rq_sh3 != 6'd0) ? (64'sd1 <<< (rq_sh3 - 6'd1)) : 64'sd0);
    rq_sh4    <= rq_sh3;  rq_bias4 <= rq_bias3;  rq_odd4 <= rq_odd3;  rq_last4 <= rq_last3;
    // q5: shift
    rq_shf5   <= rq_rnd4 >>> rq_sh4;
    rq_bias5  <= rq_bias4;  rq_odd5 <= rq_odd4;  rq_last5 <= rq_last4;
    // q6: bias and saturation
    begin
      logic signed [32:0] sum;
      // part-selects are unsigned: cast before widening or negatives break
      sum = 33'($signed(rq_shf5[31:0])) + 33'(rq_bias5);
      if (sat16_q)
        rq_val6 <= (sum >  33'sd32767) ?  32'sd32767
                 : (sum < -33'sd32767) ? -32'sd32767 : 32'(sum);
      else
        rq_val6 <= (sum >  33'sd8191) ?  32'sd8191
                 : (sum < -33'sd8191) ? -32'sd8191 : 32'(sum);
    end
    rq_odd6 <= rq_odd5;  rq_last6 <= rq_last5;
  end
  // Epilogue multipliers and shifts, latched at job start. No reset: they
  // are always written before a job uses them. No reset also keeps this
  // multiply mapped onto a DSP.
  always_ff @(posedge clk_i) begin
    if (state_q == ST_IDLE && start_strobe) begin
      add_mx_q <= reg2hw.add_mult_x.q;
      add_mh_q <= reg2hw.add_mult_h.q;
      add_sx_q <= reg2hw.add_shift.q[5:0];
      add_sh_q <= reg2hw.add_shift.q[13:8];
    end
  end

  // ---- epilogue (q2 .. q11)
  logic [NRW-1:0]     rq_row2;
  logic signed [15:0] rq_x3, rq_x4, rq_x5, rq_x6;       // residual element
  logic               rq_v7, rq_v8, rq_v9, rq_v10, rq_v11;
  logic               rq_odd7, rq_odd8, rq_odd9, rq_odd10, rq_odd11;
  logic               rq_last7, rq_last8, rq_last9, rq_last10, rq_last11;
  logic signed [31:0] rq_h7, rq_h8, rq_h9, rq_h10;      // q6 value carried along
  logic signed [63:0] rq_px7, rq_ph7, rq_px8, rq_ph8, rq_px9, rq_ph9, rq_px10, rq_ph10;
  logic signed [31:0] rq_val11;                         // final value

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rq_xcyc_q <= 1'b0;
      rq_v7 <= 1'b0; rq_v8 <= 1'b0; rq_v9 <= 1'b0; rq_v10 <= 1'b0; rq_v11 <= 1'b0;
    end else begin
      rq_xcyc_q <= rq_adv & add_q;
      rq_v7 <= rq_v6; rq_v8 <= rq_v7; rq_v9 <= rq_v8; rq_v10 <= rq_v9; rq_v11 <= rq_v10;
    end
  end
  always_ff @(posedge clk_i) begin
    if (rq_adv) rq_xaddr_q <= XOFF + (rq_m_q >> 1);
    rq_row2 <= rq_row1;
    // q2 -> q3: the residual word read the cycle after the accumulator
    rq_x3 <= rq_odd2 ? $signed(a_q[rq_row2[RW-1:0]][31:16])
                     : $signed(a_q[rq_row2[RW-1:0]][15:0]);
    rq_x4 <= rq_x3; rq_x5 <= rq_x4; rq_x6 <= rq_x5;
    // q7: the two products
    rq_px7 <= $signed(rq_x6)  * $signed({1'b0, add_mx_q});
    rq_ph7 <= $signed(rq_val6) * $signed({1'b0, add_mh_q});
    rq_h7  <= rq_val6;
    rq_odd7 <= rq_odd6; rq_last7 <= rq_last6;
    // q8
    rq_px8 <= rq_px7; rq_ph8 <= rq_ph7; rq_h8 <= rq_h7;
    rq_odd8 <= rq_odd7; rq_last8 <= rq_last7;
    // q9: rounding
    rq_px9 <= rq_px8 + ((add_sx_q != 6'd0) ? (64'sd1 <<< (add_sx_q - 6'd1)) : 64'sd0);
    rq_ph9 <= rq_ph8 + ((add_sh_q != 6'd0) ? (64'sd1 <<< (add_sh_q - 6'd1)) : 64'sd0);
    rq_h9  <= rq_h8;
    rq_odd9 <= rq_odd8; rq_last9 <= rq_last8;
    // q10: shifts
    rq_px10 <= rq_px9 >>> add_sx_q;
    rq_ph10 <= rq_ph9 >>> add_sh_q;
    rq_h10  <= rq_h9;
    rq_odd10 <= rq_odd9; rq_last10 <= rq_last9;
    // q11: sum and saturate (add mode), ReLU
    begin
      logic signed [32:0] sum;
      logic signed [31:0] v;
      sum = 33'($signed(rq_px10[31:0])) + 33'($signed(rq_ph10[31:0]));
      v = !add_q ? rq_h10
        : (sum >  33'sd8191) ?  32'sd8191
        : (sum < -33'sd8191) ? -32'sd8191 : 32'(sum);
      if (relu_q && v < 0) v = 32'sd0;
      // RQ_CLAMP: the upper limit (ReLU6 with CTRL.relu)
      rq_val11 <= (clamp_q && v > 32'(clamp_hi_q)) ? 32'(clamp_hi_q) : v;
    end
    rq_odd11 <= rq_odd10; rq_last11 <= rq_last10;
  end

  // acc value: the tile RAM read happens on the a_rd_addr presented at q0.
  // a_q is registered, so it is valid in q1. Select the right row there.
  // q12: the lookup table. 8192 words of two int16 entries (8 BRAM36),
  // written by RQ_LOAD_L and read here at v + 8192: the word (v + 8192) >> 1,
  // the half v[0] (8192 is even). The RAM's registered read is the q12
  // register; without CTRL.lut the q11 value passes through.
  (* ram_style = "block" *) logic [31:0] lut_ram [8192];
  logic [31:0]        lut_rd12;
  logic               rq_v12, rq_odd12, rq_last12, rq_hi12;
  logic [5:0]         rq_f12;         // interpolating table: fraction
  logic signed [16:0] lut_step12;     // L[i+1] - L[i]
  (* use_dsp = "no" *) logic signed [22:0] lut_prod12;   // step * f: a small multiply, in logic
  logic signed [31:0] lut_int12;      // L[i] + (step * f) >>> 6
  logic signed [31:0] rq_pass12, rq_val12;
  logic [13:0]        lut_idx11;
  assign lut_idx11   = 14'(rq_val11 + 32'sd8192);
  assign lut_ld_done = (state_q == RQ_LOAD_L) & rd_valid
                     & (lut_cnt_q == (lutint_q ? 13'd255 : 13'd8191));
  always_ff @(posedge clk_i) begin
    if ((state_q == RQ_LOAD_L) && rd_valid) lut_ram[lut_cnt_q] <= rd_data;
    lut_rd12 <= lut_ram[lutint_q ? 13'(lut_idx11[13:6]) : lut_idx11[13:1]];
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) rq_v12 <= 1'b0;
    else         rq_v12 <= rq_v11;
  end
  always_ff @(posedge clk_i) begin
    rq_odd12  <= rq_odd11; rq_last12 <= rq_last11;
    rq_hi12   <= lut_idx11[0];
    rq_f12    <= lut_idx11[5:0];
    rq_pass12 <= rq_val11;
  end
  assign lut_step12 = 17'($signed(lut_rd12[31:16])) - 17'($signed(lut_rd12[15:0]));
  assign lut_prod12 = lut_step12 * $signed({1'b0, rq_f12});
  assign lut_int12  = 32'($signed(lut_rd12[15:0])) + 32'(lut_prod12 >>> 6);
  assign rq_val12 = !lut_q   ? rq_pass12
                  : lutint_q ? lut_int12
                  : rq_hi12  ? 32'($signed(lut_rd12[31:16])) : 32'($signed(lut_rd12[15:0]));
  assign rq_acc1 = !a16_q ? a_q[rq_row1[RW-1:0]]
                 : rq_row1[0] ? 32'($signed(a_q[rq_row1[RW-1:0]][31:16]))
                              : 32'($signed(a_q[rq_row1[RW-1:0]][15:0]));

  // "last pair of this output row" travels with the element
  logic rq_row_end0, rq_row_end1, rq_row_end2, rq_row_end3, rq_row_end4, rq_row_end5, rq_row_end6;
  logic rq_row_end7, rq_row_end8, rq_row_end9, rq_row_end10, rq_row_end11, rq_row_end12;
  assign rq_row_end0 = (rq_m_q == rq_mlen - 1'b1);
  logic [AW-1:0] rq_mi [1:12];         // the element's m, q1 .. q12 (CTRL.msums)
  logic          rq_fr [1:12];         // ... and whether it is in the job's first row
  always_ff @(posedge clk_i) begin
    rq_mi[1] <= rq_m_q;
    rq_fr[1] <= (rq_n_q == '0);
    for (int i = 2; i <= 12; i++) begin
      rq_mi[i] <= rq_mi[i-1];
      rq_fr[i] <= rq_fr[i-1];
    end
    rq_row_end1 <= rq_row_end0; rq_row_end2 <= rq_row_end1; rq_row_end3 <= rq_row_end2;
    rq_row_end4 <= rq_row_end3; rq_row_end5 <= rq_row_end4; rq_row_end6 <= rq_row_end5;
    rq_row_end7 <= rq_row_end6; rq_row_end8 <= rq_row_end7; rq_row_end9 <= rq_row_end8;
    rq_row_end10 <= rq_row_end9; rq_row_end11 <= rq_row_end10;
    rq_row_end12 <= rq_row_end11;
  end

  // Largest |out| of the job, for the consumer of the result (the residual
  // add needs the range of its operands and would otherwise scan them).
  // Output row statistics (CTRL.ostats): the rows reach q12 in order, so a
  // row counter and a running {max, min} suffice; at each row's end the
  // pair goes into a small LUT RAM, which RQ_STATS writes out.
  logic [31:0]        os_ram [NROWS];
  logic [NRW-1:0]     os_row_q;
  logic               os_first_q;
  logic signed [15:0] os_max_q, os_min_q;
  always_ff @(posedge clk_i) begin
    if (state_q != RQ_OUT) begin
      os_row_q   <= '0;
      os_first_q <= 1'b1;
    end else if (rq_v12) begin
      logic signed [15:0] v, mx, mn;
      v  = rq_val12[15:0];
      mx = (os_first_q || v > os_max_q) ? v : os_max_q;
      mn = (os_first_q || v < os_min_q) ? v : os_min_q;
      os_max_q <= mx;
      os_min_q <= mn;
      if (rq_last12 || rq_row_end12) begin
        os_ram[os_row_q[RW-1:0]] <= {mx, mn};
        os_row_q   <= os_row_q + 1'b1;
        os_first_q <= 1'b1;
      end else begin
        os_first_q <= 1'b0;
      end
    end
  end
  // Row sums (CTRL.osums): after q12 the value's square goes through one
  // DSP48 with its input, multiplier and output registers (q13..q15);
  // at q15 the square goes into a 40-bit sum (a row has at most KWORDS
  // values below 2^26), the value into a 32-bit one, and at the row's end
  // both into LUT RAMs. The row counter restarts in ST_IDLE, which every
  // job passes: the last value reaches q15 after RQ_OUT may have ended.
  logic [31:0]        os_sum_ram [NROWS];
  logic [31:0]        os_sql_ram [NROWS];
  logic [7:0]         os_sqh_ram [NROWS];
  logic [NRW-1:0]     os_row15_q;
  logic               os_v13_q, os_v14_q, os_v15_q, os_end13_q, os_end14_q, os_end15_q;
  logic               os_first15_q;
  (* use_dsp = "yes" *) logic signed [15:0] os_x13_q;
  (* use_dsp = "yes" *) logic signed [31:0] os_sq14_q, os_sq15_q;
  logic signed [15:0] os_x14_q, os_x15_q;
  // the accumulators in logic: in a DSP48 they would be an adder with an
  // unregistered feedback path
  (* use_dsp = "no" *) logic signed [31:0] os_sum_q;
  (* use_dsp = "no" *) logic [39:0]        os_sq_q;
  assign os_busy = os_v13_q | os_v14_q | os_v15_q;
  always_ff @(posedge clk_i) begin
    os_v13_q   <= (state_q == RQ_OUT) & rq_v12;
    os_x13_q   <= rq_val12[15:0];
    os_end13_q <= rq_last12 | rq_row_end12;
    os_sq14_q  <= os_x13_q * os_x13_q;
    os_x14_q   <= os_x13_q;
    os_v14_q   <= os_v13_q;
    os_end14_q <= os_end13_q;
    os_sq15_q  <= os_sq14_q;
    os_x15_q   <= os_x14_q;
    os_v15_q   <= os_v14_q;
    os_end15_q <= os_end14_q;
  end
  always_ff @(posedge clk_i) begin
    if (state_q == ST_IDLE) begin
      os_row15_q   <= '0;
      os_first15_q <= 1'b1;
    end else if (os_v15_q) begin
      logic signed [31:0] sm;
      logic [39:0]        sq;
      sm = (os_first15_q ? 32'sd0 : os_sum_q) + 32'(os_x15_q);
      sq = (os_first15_q ? 40'd0 : os_sq_q) + 40'($unsigned(os_sq15_q));
      os_sum_q <= sm;
      os_sq_q  <= sq;
      if (os_end15_q) begin
        os_sum_ram[os_row15_q[RW-1:0]] <= sm;
        os_sql_ram[os_row15_q[RW-1:0]] <= sq[31:0];
        os_sqh_ram[os_row15_q[RW-1:0]] <= sq[39:32];
        os_row15_q   <= os_row15_q + 1'b1;
        os_first15_q <= 1'b1;
      end else begin
        os_first15_q <= 1'b0;
      end
    end
  end

  // RQ_STATS: word os_t_q; with CTRL.osums four per row (row = os_t_q / 4)
  logic [RW-1:0]  os_row;
  assign os_nw  = msums_q ? 12'(m_len_q) : osums_q ? 12'({n_rows_q, 2'b00}) : 12'(n_rows_q);
  assign os_row = osums_q ? os_t_q[RW+1:2] : os_t_q[RW-1:0];
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni)                   os_t_q <= '0;
    else if (state_q != RQ_STATS)  os_t_q <= '0;
    else if (issue_wr)             os_t_q <= os_t_q + 1'b1;
  end
  assign os_wr_req  = (state_q == RQ_STATS) & (os_t_q != os_nw) & (~msums_q | ms_ok_q);
  assign os_wr_addr = s_ptr_q + 32'(os_t_q) * 32'd4;
  // CTRL.msums: each m's sum over the job's rows, in a block RAM with a
  // registered read. RQ_OUT reads m at q11 and writes the sum at q12 (the
  // same m comes back M_LEN >= 2 elements later, after the write);
  // RQ_STATS reads word os_t_q and writes it a cycle later (ms_ok_q).
  (* ram_style = "block" *) logic [31:0] msum_ram [KWORDS];
  logic [31:0] msum_rd_q;
  always_ff @(posedge clk_i) begin
    msum_rd_q <= msum_ram[(state_q == RQ_STATS) ? AW'(os_t_q) : rq_mi[11]];
    if (msums_q && state_q == RQ_OUT && rq_v12)
      msum_ram[rq_mi[12]] <= rq_fr[12] ? rq_val12 : msum_rd_q + rq_val12;
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) ms_ok_q <= 1'b0;
    else         ms_ok_q <= (state_q == RQ_STATS) & ~issue_wr;
  end
  always_comb begin
    os_wr_data = os_ram[os_row];
    if (msums_q)
      os_wr_data = msum_rd_q;
    else if (osums_q)
      unique case (os_t_q[1:0])
        2'd0:    os_wr_data = os_ram[os_row];
        2'd1:    os_wr_data = os_sum_ram[os_row];
        2'd2:    os_wr_data = os_sql_ram[os_row];
        default: os_wr_data = {24'd0, os_sqh_ram[os_row]};
      endcase
  end
  // LERP job (CTRL.lerp): word j of tile rows 0 (top) and 1 (bottom) is
  // read (phase 0) and, a cycle later, its interpolation written (phase
  // 1); the next word follows the write's acceptance. Two words per bus
  // word at most, the bus's rate anyway. Per int16 lane
  // t + (((b - t) * w) >>> 8), which is (t (256 - w) + b w) >> 8 exactly
  // since 256 t is a multiple of 256. The small multiplies are in logic.
  logic               lp_ph_q;
  logic signed [16:0] lp_d0, lp_d1;
  (* use_dsp = "no" *) logic signed [26:0] lp_p0, lp_p1;
  assign lp_d0 = 17'($signed(a_q[1][15:0]))  - 17'($signed(a_q[0][15:0]));
  assign lp_d1 = 17'($signed(a_q[1][31:16])) - 17'($signed(a_q[0][31:16]));
  assign lp_p0 = lp_d0 * $signed({1'b0, add_mx_q[8:0]});
  assign lp_p1 = lp_d1 * $signed({1'b0, add_mx_q[8:0]});
  assign lp_wr_data = {16'($signed(a_q[0][31:16]) + 16'(lp_p1 >>> 8)),
                       16'($signed(a_q[0][15:0])  + 16'(lp_p0 >>> 8))};
  assign lp_wr_req  = (state_q == ST_LERP) & lp_ph_q;
  assign lp_wr_addr = c_ptr_q + {lp_j_q[AW-1:0], 2'b00};
  assign lp_done    = lp_wr_req & issue_wr & (lp_j_q == {1'b0, k_words - 1'b1});
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      lp_j_q  <= '0;
      lp_ph_q <= 1'b0;
    end else if (state_q != ST_LERP) begin
      lp_j_q  <= '0;
      lp_ph_q <= 1'b0;
    end else if (!lp_ph_q) begin
      lp_ph_q <= 1'b1;
    end else if (issue_wr) begin
      lp_j_q  <= lp_j_q + 1'b1;
      lp_ph_q <= 1'b0;
    end
  end

  // Result RAM (CTRL.onchip). The drain writes accumulator t of weight row
  // m at C_ADDR + m*C_STRIDE + t (words); a requantisation job reads its
  // chunk at A_ADDR + m*A_STRIDE + n, one word per cycle, into the tile
  // RAM as a bus load would (acc_valid / cr_rdata_q replace rd_valid /
  // rd_data). Saves the int32 results' trip to DDR3 and back.
  (* ram_style = "block" *) logic [31:0] cr_ram [CRW];
  logic [CRA-1:0] cr_base_q;             // request side: current row's first word
  logic [NRW-1:0] cr_n_q;                // request side: column
  logic [AW-1:0]  cr_m_q;                // request side: row
  logic           cr_act_q;              // request side: words left to read
  assign acc_valid = onchip_q ? cr_v2_q : rd_valid;
  always_ff @(posedge clk_i) begin
    if (dr_act_q && onchip_q && t_is_acc && (t_q != n_wr))
      cr_ram[CRA'(c_ptr_q) + CRA'(t_q)] <= dr_q[t_q[RW-1:0]];
    cr_rdata_q <= cr_ram[cr_base_q + CRA'(cr_n_q)];
    cr_rdata2_q <= cr_rdata_q;
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      cr_v_q   <= 1'b0;
      cr_v2_q  <= 1'b0;
      cr_act_q <= 1'b0;
    end else begin
      cr_v_q <= (state_q == RQ_LOAD_ACC) & onchip_q & cr_act_q;
      cr_v2_q <= cr_v_q & (state_q == RQ_LOAD_ACC);
      if ((rq_p_done | dp_done) & onchip_q) begin
        cr_act_q <= 1'b1;
      end else if ((state_q == RQ_LOAD_ACC) & cr_act_q
                   & (cr_n_q == n_rows_q - 1'b1) & (cr_m_q == rq_mlen - 1'b1)) begin
        cr_act_q <= 1'b0;
      end
    end
  end
  always_ff @(posedge clk_i) begin
    if (rq_p_done | dp_done) begin
      cr_base_q <= CRA'(a_addr_q);
      cr_n_q    <= '0;
      cr_m_q    <= '0;
    end else if ((state_q == RQ_LOAD_ACC) & cr_act_q) begin
      if (cr_n_q == n_rows_q - 1'b1) begin
        cr_n_q    <= '0;
        cr_m_q    <= cr_m_q + 1'b1;
        cr_base_q <= cr_base_q + CRA'(a_stride_q);
      end else begin
        cr_n_q <= cr_n_q + 1'b1;
      end
    end
  end
  logic [31:0] rq_amax_q;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rq_amax_q <= '0;
    end else if (start_strobe && (start_requant || start_ln || start_vadd)) begin
      rq_amax_q <= '0;
    end else if (va_push) begin
      logic [31:0] ae, ao;
      ae = (va_m5 < 0) ? 32'(-va_m5) : 32'(va_m5);
      ao = (va_n5 < 0) ? 32'(-va_n5) : 32'(va_n5);
      if (ae > rq_amax_q && ae >= ao) rq_amax_q <= ae;
      else if (ao > rq_amax_q)        rq_amax_q <= ao;
    end else if (ln_v7 && ln_p2_7) begin
      logic [31:0] ae, ao, am;
      ae = (ln_ve7 < 0) ? 32'(-ln_ve7) : 32'(ln_ve7);
      ao = (ln_vo7 < 0) ? 32'(-ln_vo7) : 32'(ln_vo7);
      am = (ae > ao) ? ae : ao;
      if (am > rq_amax_q) rq_amax_q <= am;
    end else if (rq_v12) begin
      rq_amax_q <= (rq_val12 < 0) ? (32'(-rq_val12) > rq_amax_q ? 32'(-rq_val12) : rq_amax_q)
                                  : (32'(rq_val12)  > rq_amax_q ? 32'(rq_val12)  : rq_amax_q);
    end
  end

  // Pair the even element with the odd one and enqueue the word.
  logic        rq_fifo_push;
  logic [63:0] rq_fifo_wdata;   // {addr, data}
  logic        ln_push;          // LN_P2: an output word (declared here for the FIFO)
  logic [31:0] ln_optr_q;        // its address
  assign ln_push       = ln_v7 & ln_p2_7;
  assign rq_fifo_push  = (rq_v12 & rq_odd12) | ln_push | hl_push | va_push;
  assign rq_fifo_wdata = va_push ? {va_optr_q, va_o5}
                       : hl_push ? {hl_optr_q, hl_o3}
                       : ln_push ? {ln_optr_q, ln_vo7[15:0], ln_ve7[15:0]}
                                 : {rq_out_ptr_q, rq_val12[15:0], rq_prev_q};

  always_ff @(posedge clk_i) begin
    if (rq_v12 & ~rq_odd12) rq_prev_q <= rq_val12[15:0];
  end

  // Output FIFO and write issue. rq_out_ptr_q walks the output row: +4 per
  // pair, and jumps to the next row (C_STRIDE further) after the last pair.
  logic [63:0] rq_fifo [RQ_FIFO_D];    // queued {address, data} output words, awaiting the bus
  logic [$clog2(RQ_FIFO_D)-1:0] rq_fifo_wr_q;  // next slot to fill
  logic [$clog2(RQ_FIFO_D)-1:0] rq_fifo_rd_q;  // next slot to write out
  logic [$clog2(RQ_FIFO_D):0]   rq_fifo_cnt_q; // words currently queued
  logic        rq_fifo_pop;    // this cycle, the queued word at rq_fifo_rd_q is issued on the bus
  logic        rq_drained_q;    // every element has been enqueued

  assign rq_wr_req  = (rq_fifo_cnt_q != '0);
  assign rq_wr_addr = rq_fifo[rq_fifo_rd_q][63:32];
  assign rq_wr_data = rq_fifo[rq_fifo_rd_q][31:0];
  assign rq_fifo_pop = issue_wr & (state_q == RQ_OUT || state_q == LN_P2 || state_q == HL_OUT
                                   || state_q == VA_OUT);

  // Produce while there is room for what is in flight plus a margin.
  logic rq_last_seen_q;        // the last element has entered the pipeline
  assign rq_adv = (state_q == RQ_OUT) & ~rq_drained_q & ~rq_last_seen_q & ~rq_xcyc_q
                & (rq_fifo_cnt_q < ($clog2(RQ_FIFO_D)+1)'(RQ_FIFO_D - RQ_STAGES - 1));
  assign rq_out_done = (state_q == RQ_OUT) & rq_drained_q & (rq_fifo_cnt_q == '0);

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      rq_fifo_wr_q  <= '0;
      rq_fifo_rd_q  <= '0;
      rq_fifo_cnt_q <= '0;
      rq_drained_q  <= 1'b0;
      rq_last_seen_q <= 1'b0;
      rq_out_ptr_q  <= '0;
      rq_row_ptr_q  <= '0;
    end else begin
      if (state_q != RQ_OUT) begin
        rq_drained_q   <= 1'b0;
        rq_last_seen_q <= 1'b0;
        rq_out_ptr_q   <= c_ptr_q;
        rq_row_ptr_q   <= c_ptr_q;
      end
      if (rq_adv & rq_last_elem) rq_last_seen_q <= 1'b1;
      if (rq_v12 & rq_last12)    rq_drained_q   <= 1'b1;
      if (rq_fifo_push) begin
        rq_fifo[rq_fifo_wr_q] <= rq_fifo_wdata;
        rq_fifo_wr_q <= rq_fifo_wr_q + 1'b1;
        // next word: along the row, or the next row after the row's last pair
        if (rq_last12 || rq_row_end12) begin
          rq_out_ptr_q <= rq_row_ptr_q + c_stride_q;
          rq_row_ptr_q <= rq_row_ptr_q + c_stride_q;
        end else begin
          rq_out_ptr_q <= rq_out_ptr_q + 32'd4;
        end
      end
      if (rq_fifo_pop) rq_fifo_rd_q <= rq_fifo_rd_q + 1'b1;
      unique case ({rq_fifo_push, rq_fifo_pop})
        2'b10:   rq_fifo_cnt_q <= rq_fifo_cnt_q + 1'b1;
        2'b01:   rq_fifo_cnt_q <= rq_fifo_cnt_q - 1'b1;
        default: ;
      endcase
    end
  end
