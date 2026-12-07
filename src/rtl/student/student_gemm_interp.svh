// Included by student_gemm.sv inside module student_gemm.
// Horizontal interpolation.
// This file is not a module. It uses the signals of student_gemm.

  // ------------------------------------------------ horizontal interpolation
  //
  // HL_OUT, output pixel j (outer), word c (inner):
  //   H0 tile word c of every row, table row j (parameter RAM)
  //   H1 the two source pixels selected (x0, x1 from the table)
  //   H2 per lane a + (((b - a) * w) >>> 8), the small products in logic
  //   then the word is queued at C_ADDR + j*C_STRIDE + 4c
  logic           hl_all_q, hl_v1, hl_v2, hl_v3, hl_e1, hl_e2, hl_e3;
  logic [31:0]    hl_a2, hl_b2;
  logic [8:0]     hl_w2;
  logic [31:0]    hl_orow_q;
  logic           hl_issue;
  assign hl_issue = (state_q == HL_OUT) & ~hl_all_q
                  & (rq_fifo_cnt_q < ($clog2(RQ_FIFO_D)+1)'(RQ_FIFO_D - 8));
  always_ff @(posedge clk_i) begin
    if (state_q != HL_OUT) begin
      hl_j_q <= '0; hl_c_q <= '0; hl_all_q <= 1'b0;
    end else if (hl_issue) begin
      if (hl_c_q == k_words - 1'b1) begin
        hl_c_q <= '0;
        if (hl_j_q == rq_mlen - 1'b1) hl_all_q <= 1'b1;
        else                          hl_j_q   <= hl_j_q + 1'b1;
      end else begin
        hl_c_q <= hl_c_q + 1'b1;
      end
    end
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      hl_v1 <= 1'b0; hl_v2 <= 1'b0; hl_v3 <= 1'b0;
    end else begin
      hl_v1 <= hl_issue; hl_v2 <= hl_v1; hl_v3 <= hl_v2;
    end
  end
  (* use_dsp = "no" *) logic signed [25:0] hl_p0, hl_p1;
  logic signed [16:0] hl_d0, hl_d1;
  assign hl_d0 = 17'($signed(hl_b2[15:0]))  - 17'($signed(hl_a2[15:0]));
  assign hl_d1 = 17'($signed(hl_b2[31:16])) - 17'($signed(hl_a2[31:16]));
  assign hl_p0 = hl_d0 * $signed({1'b0, hl_w2});
  assign hl_p1 = hl_d1 * $signed({1'b0, hl_w2});
  always_ff @(posedge clk_i) begin
    hl_e1 <= (hl_c_q == k_words - 1'b1);
    // H1 -> H2: the two pixels (rq_mult1 = x0 | x1 << 16, rq_bias1 = w)
    hl_a2 <= a_q[rq_mult1[RW-1:0]];
    hl_b2 <= a_q[rq_mult1[16 +: RW]];
    hl_w2 <= rq_bias1[8:0];
    hl_e2 <= hl_e1;
    // H3: the interpolated word
    // CTRL.pmax: per lane the larger of the two pixels
    hl_o3 <= pmax_q
           ? {($signed(hl_b2[31:16]) > $signed(hl_a2[31:16])) ? hl_b2[31:16] : hl_a2[31:16],
              ($signed(hl_b2[15:0])  > $signed(hl_a2[15:0]))  ? hl_b2[15:0]  : hl_a2[15:0]}
           : {16'($signed(hl_a2[31:16]) + 16'(hl_p1 >>> 8)),
              16'($signed(hl_a2[15:0])  + 16'(hl_p0 >>> 8))};
    hl_e3 <= hl_e2;
  end
  assign hl_push = hl_v3;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      hl_optr_q <= '0; hl_orow_q <= '0;
    end else if (state_q != HL_OUT) begin
      hl_optr_q <= c_ptr_q; hl_orow_q <= c_ptr_q;
    end else if (hl_push) begin
      if (hl_e3) begin
        hl_optr_q <= hl_orow_q + c_stride_q;
        hl_orow_q <= hl_orow_q + c_stride_q;
      end else begin
        hl_optr_q <= hl_optr_q + 32'd4;
      end
    end
  end
  assign hl_done = (state_q == HL_OUT) & hl_all_q & ~hl_v1 & ~hl_v2 & ~hl_v3
                 & (rq_fifo_cnt_q == '0);
