// Included by student_gemm.sv inside module student_gemm.
// Vector add.
// This file is not a module. It uses the signals of student_gemm.

  // ------------------------------------------------------------ vector add
  //
  // VA_OUT, word c of the two tile rows a (row 0) and b (row 1):
  //   V0 read word c   V1 the words arrive   V2, V3 the four products (DSP)
  //   V4 rounding and shift   V5 sum, saturation; then the word is queued
  //   at C_ADDR + 4c
  logic               va_all_q, va_v1, va_v2, va_v3, va_v4, va_v5, va_issue;
  logic signed [15:0] va_a0, va_a1, va_b0, va_b1;
  (* use_dsp = "yes" *) logic signed [48:0] va_pa0, va_pa1, va_pb0, va_pb1;
  (* use_dsp = "yes" *) logic signed [48:0] va_qa0, va_qa1, va_qb0, va_qb1;
  logic signed [31:0] va_ra0, va_ra1, va_rb0, va_rb1;
  assign va_issue = (state_q == VA_OUT) & ~va_all_q
                  & (rq_fifo_cnt_q < ($clog2(RQ_FIFO_D)+1)'(RQ_FIFO_D - 8));
  always_ff @(posedge clk_i) begin
    if (state_q != VA_OUT) begin
      va_c_q <= '0; va_all_q <= 1'b0;
    end else if (va_issue) begin
      if (va_c_q == k_words - 1'b1) va_all_q <= 1'b1;
      else                          va_c_q   <= va_c_q + 1'b1;
    end
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      va_v1 <= 1'b0; va_v2 <= 1'b0; va_v3 <= 1'b0; va_v4 <= 1'b0; va_v5 <= 1'b0;
    end else begin
      va_v1 <= va_issue; va_v2 <= va_v1; va_v3 <= va_v2; va_v4 <= va_v3; va_v5 <= va_v4;
    end
  end
  always_ff @(posedge clk_i) begin
    // V1 -> V2: the lanes and their products
    va_pa0 <= $signed(a_q[0][15:0])  * $signed({1'b0, add_mx_q});
    va_pa1 <= $signed(a_q[0][31:16]) * $signed({1'b0, add_mx_q});
    va_pb0 <= $signed(a_q[1][15:0])  * $signed({1'b0, add_mh_q});
    va_pb1 <= $signed(a_q[1][31:16]) * $signed({1'b0, add_mh_q});
    // V3: the DSP output registers
    va_qa0 <= va_pa0; va_qa1 <= va_pa1; va_qb0 <= va_pb0; va_qb1 <= va_pb1;
    // V4: round(v m / 2^s), the low 32 bits
    va_ra0 <= 32'((64'(va_qa0) + ((add_sx_q != 6'd0) ? (64'sd1 <<< (add_sx_q - 6'd1)) : 64'sd0)) >>> add_sx_q);
    va_ra1 <= 32'((64'(va_qa1) + ((add_sx_q != 6'd0) ? (64'sd1 <<< (add_sx_q - 6'd1)) : 64'sd0)) >>> add_sx_q);
    va_rb0 <= 32'((64'(va_qb0) + ((add_sh_q != 6'd0) ? (64'sd1 <<< (add_sh_q - 6'd1)) : 64'sd0)) >>> add_sh_q);
    va_rb1 <= 32'((64'(va_qb1) + ((add_sh_q != 6'd0) ? (64'sd1 <<< (add_sh_q - 6'd1)) : 64'sd0)) >>> add_sh_q);
    // V5: sum, 14-bit saturation
    begin
      logic signed [32:0] s0, s1;
      // CTRL.pmax: the larger of the two scaled values instead of their sum
      s0 = pmax_q ? ((va_ra0 > va_rb0) ? 33'(va_ra0) : 33'(va_rb0)) : 33'(va_ra0) + 33'(va_rb0);
      s1 = pmax_q ? ((va_ra1 > va_rb1) ? 33'(va_ra1) : 33'(va_rb1)) : 33'(va_ra1) + 33'(va_rb1);
      va_m5 <= (s0 > 33'sd8191) ? 16'sd8191 : (s0 < -33'sd8191) ? -16'sd8191 : 16'(s0);
      va_n5 <= (s1 > 33'sd8191) ? 16'sd8191 : (s1 < -33'sd8191) ? -16'sd8191 : 16'(s1);
    end
  end
  assign va_o5   = {va_n5, va_m5};
  assign va_push = va_v5;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni)                  va_optr_q <= '0;
    else if (state_q != VA_OUT)   va_optr_q <= c_ptr_q;
    else if (va_push)             va_optr_q <= va_optr_q + 32'd4;
  end
  assign va_done = (state_q == VA_OUT) & va_all_q & ~va_v1 & ~va_v2 & ~va_v3 & ~va_v4 & ~va_v5
                 & (rq_fifo_cnt_q == '0);
