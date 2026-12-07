// SPDX-License-Identifier: CC0-1.0
// SPDX-FileCopyrightText: 2026 RVLab Student Project
//
// Unit testbench for the int8 GEMM accelerator.
//
// It drives the register interface exactly the way dav2_accel.c does -- same
// tiling loop, same register order -- against a TL-UL memory that answers out
// of order, and compares every output word against a behavioural model.
//
// Run:  flow student_gemm_tb.sim_rtl_xsim        (seconds)
//
// Or standalone:
//   xvlog -sv <pkgs> <tlul sources> src/rtl/student/student_gemm.sv \
//              src/tb/tlul_test_mem.sv src/tb/student_gemm_tb.sv
//   xelab work.student_gemm_tb -s gemm && xsim gemm -runall
//
// This is the fast, ideal-memory test. Its siblings cover what it cannot:
//   student_gemm_droprsp_tb   a read response deliberately dropped
//   student_gemm_ddrpath_tb   the real DDR3 cache in the path
// A shape that passes here but fails on the board (as 81x588x384 once did)
// is therefore a memory-path fault, not an accelerator fault -- that
// distinction is exactly what this bench is for.

module student_gemm_tb;

  localparam int unsigned NROWS       = 128;   // the board setting (student.sv)
  localparam int unsigned KMAX        = 2048;
  localparam int unsigned OUTSTANDING = 8;

  localparam logic [31:0] MEM_BASE = 32'h8000_0000;
  localparam logic [31:0] A_BASE   = 32'h8000_0000;
  localparam logic [31:0] W_BASE   = 32'h8002_0000;
  localparam logic [31:0] C_BASE   = 32'h8006_0000;

  // Register offsets, from student_gemm.hjson.
  localparam logic [31:0] R_STATUS   = 32'h00;
  localparam logic [31:0] R_CTRL     = 32'h04;
  localparam logic [31:0] R_A_ADDR   = 32'h08;
  localparam logic [31:0] R_W_ADDR   = 32'h0c;
  localparam logic [31:0] R_C_ADDR   = 32'h10;
  localparam logic [31:0] R_C_STRIDE = 32'h14;
  localparam logic [31:0] R_K_LEN    = 32'h18;
  localparam logic [31:0] R_M_LEN    = 32'h1c;
  localparam logic [31:0] R_N_ROWS   = 32'h20;
  localparam logic [31:0] R_CAPS     = 32'h24;
  localparam logic [31:0] R_CYCLES   = 32'h28;
  localparam logic [31:0] R_A_STRIDE = 32'h3c;
  localparam logic [31:0] R_W_STRIDE = 32'h40;
  localparam logic [31:0] R_S_ADDR   = 32'h44;
  localparam logic [31:0] R_P_ADDR   = 32'h48;
  localparam logic [31:0] R_RQ_AMAX  = 32'h4c;
  localparam logic [31:0] R_G_ADDR   = 32'h50;
  localparam logic [31:0] R_G_GEOM   = 32'h54;
  localparam logic [31:0] R_G_CHAN   = 32'h58;
  localparam logic [31:0] R_G_CONV   = 32'h5c;
  localparam logic [31:0] R_G_START  = 32'h60;
  localparam logic [31:0] I_BASE     = 32'h8012_0000;   // gather: input image
  localparam logic [31:0] R_X_ADDR   = 32'h64;
  localparam logic [31:0] R_ADD_MX   = 32'h68;
  localparam logic [31:0] R_ADD_MH   = 32'h6c;
  localparam logic [31:0] R_ADD_SH   = 32'h70;
  localparam logic [31:0] R_LUT_ADDR = 32'h74;
  localparam logic [31:0] R_LN_ZS    = 32'h78;
  localparam logic [31:0] R_LN_FM    = 32'h7c;
  localparam logic [31:0] R_LN_INVM  = 32'h80;
  localparam logic [31:0] R_LN_SH    = 32'h84;
  localparam logic [31:0] R_LN_YLO   = 32'h88;
  localparam logic [31:0] R_LN_YHI   = 32'h8c;
  localparam logic [31:0] R_RNG_S    = 32'h90;
  localparam logic [31:0] R_RNG_B    = 32'h94;
  localparam logic [31:0] R_RNG_E    = 32'h98;
  localparam logic [31:0] R_RNG_BM   = 32'h9c;
  localparam logic [31:0] R_RNG_BSH  = 32'ha0;
  localparam logic [31:0] R_DP_FK    = 32'ha4;
  localparam logic [31:0] R_DP_GB    = 32'ha8;
  localparam logic [31:0] R_DP_SH    = 32'hac;
  localparam logic [31:0] R_DP_M0    = 32'hb0;
  localparam logic [31:0] R_RNG_XLO  = 32'hb4;
  localparam logic [31:0] R_RNG_XHI  = 32'hb8;
  localparam logic [31:0] R_RNG_NLO  = 32'hbc;
  localparam logic [31:0] R_RNG_NHI  = 32'hc0;
  localparam logic [31:0] R_RQ_CLAMP = 32'hc4;
  localparam logic [31:0] R_G_PITCH  = 32'hc8;
  localparam logic [31:0] RS_BASE    = 32'h8018_0000;   // range table: scales
  localparam logic [31:0] RB_BASE    = 32'h8018_8000;   // range table: biases
  localparam logic [31:0] L_BASE     = 32'h801C_0000;   // requant: lookup table
  localparam logic [31:0] X_BASE     = 32'h8016_0000;   // requant: residual
  localparam logic [31:0] S_BASE     = 32'h800C_0000;   // per-row {max,min}
  localparam logic [31:0] P_BASE     = 32'h800D_0000;   // requant params
  localparam logic [31:0] O_BASE     = 32'h800E_0000;   // requant output

  logic clk;
  logic rst_n;

  // 50 MHz, matching sys_clk.
  always begin
    clk = '1;
    #10000;
    clk = '0;
    #10000;
  end

  tlul_pkg::tl_h2d_t reg_h2d;
  tlul_pkg::tl_d2h_t reg_d2h;
  tlul_pkg::tl_h2d_t mem_h2d;
  tlul_pkg::tl_d2h_t mem_d2h;

  student_gemm #(
      .NROWS      (NROWS),
      .KMAX       (KMAX),
      .OUTSTANDING(OUTSTANDING)
  ) dut (
      .clk_i     (clk),
      .rst_ni    (rst_n),
      .tl_i      (reg_h2d),
      .tl_o      (reg_d2h),
      .tl_host_i (mem_d2h),
      .tl_host_o (mem_h2d)
  );

  tlul_test_mem #(
      .SIZE_WORDS(524288),
      .BASE_ADDR (MEM_BASE),
      .DEPTH     (OUTSTANDING)
  ) memory (
      .clk_i (clk),
      .rst_ni(rst_n),
      .tl_i  (mem_h2d),
      .tl_o  (mem_d2h)
  );

  tlul_test_host bus (
      .clk_i (clk),
      .rst_no(rst_n),
      .tl_i  (reg_d2h),
      .tl_o  (reg_h2d)
  );

  // --------------------------------------------------- host A-channel X check
  //
  // The real TL-UL sockets push the whole request struct through a
  // prim_fifo_sync whose DataKnown_A assertion fails on any X, so an unknown
  // in a "don't care" field (a_data on a read, say) is a real bug even though
  // a permissive memory model would never notice.

  int x_errors;

  always @(posedge clk) begin
    if (rst_n && mem_h2d.a_valid) begin
      if ($isunknown({mem_h2d.a_opcode, mem_h2d.a_param, mem_h2d.a_size,
                      mem_h2d.a_source, mem_h2d.a_address, mem_h2d.a_mask,
                      mem_h2d.a_data, mem_h2d.a_user})) begin
        if (x_errors < 5)
          $display("  FAIL: X on host A channel at %0t: op=%0d addr=%h data=%h src=%h mask=%h",
                   $time, mem_h2d.a_opcode, mem_h2d.a_address, mem_h2d.a_data,
                   mem_h2d.a_source, mem_h2d.a_mask);
        x_errors++;
      end
    end
  end

  // ------------------------------------------------------------- reference

  int errors;
  int checks;

  function automatic int mem_word(input logic [31:0] addr);
    return int'((addr - MEM_BASE) >> 2);
  endfunction

  // Activations are int16, two per memory word.
  task automatic poke_a(input int n, input int k, input int kdim,
                        input logic signed [15:0] val);
    int elem = n * kdim + k;
    int widx = mem_word(A_BASE) + (elem >> 1);
    if (elem[0]) memory.mem[widx][31:16] = val;
    else         memory.mem[widx][15:0]  = val;
  endtask

  // Weights are int8, four per memory word.
  task automatic poke_w(input int m, input int k, input int kdim,
                        input logic signed [7:0] val);
    int elem = m * kdim + k;
    int widx = mem_word(W_BASE) + (elem >> 2);
    memory.mem[widx][(elem % 4) * 8 +: 8] = val;
  endtask

  function automatic logic signed [15:0] peek_a(input int n, input int k, input int kdim);
    int elem = n * kdim + k;
    int widx = mem_word(A_BASE) + (elem >> 1);
    return elem[0] ? memory.mem[widx][31:16] : memory.mem[widx][15:0];
  endfunction

  function automatic logic signed [7:0] peek_w(input int m, input int k, input int kdim);
    int elem = m * kdim + k;
    int widx = mem_word(W_BASE) + (elem >> 2);
    return memory.mem[widx][(elem % 4) * 8 +: 8];
  endfunction

  // ---------------------------------------------------------------- driver

  logic [31:0] stats_addr = 32'h0;    // S_ADDR for the next GEMM jobs (0 = off)
  logic [31:0] ctrl_extra = 32'h0;    // extra CTRL bits for the next GEMM jobs (CTRL.w16)

  // One accelerator job, i.e. one tile of nt activation rows.
  task automatic run_job(input logic [31:0] a_addr,
                         input logic [31:0] w_addr,
                         input logic [31:0] c_addr,
                         input int          c_stride,
                         input int          kdim,
                         input int          mdim,
                         input int          nt,
                         input int          a_stride,
                         input int          w_stride);
    logic [31:0] st;
    int guard;

    bus.put_word(R_A_ADDR,   a_addr);
    bus.put_word(R_W_ADDR,   w_addr);
    bus.put_word(R_A_STRIDE, a_stride);
    bus.put_word(R_W_STRIDE, w_stride);
    bus.put_word(R_S_ADDR,   stats_addr);
    bus.put_word(R_C_ADDR,   c_addr);
    bus.put_word(R_C_STRIDE, c_stride);
    bus.put_word(R_K_LEN,    kdim);
    bus.put_word(R_M_LEN,    mdim);
    bus.put_word(R_N_ROWS,   nt);
    bus.put_word(R_CTRL,     32'h1 | ctrl_extra);

    guard = 0;
    forever begin
      bus.get_word(R_STATUS, st);
      if (!(st & 32'h1)) break;
      if (++guard > 100000) begin
        $display("FAIL: job did not finish (status=0x%08x)", st);
        errors++;
        return;
      end
    end
    if (st & 32'h4) begin
      $display("FAIL: bus error latched (status=0x%08x)", st);
      errors++;
    end
  endtask

  // Full GEMM, tiled the way dav2_accel_qgemm() tiles it.
  //
  // kfull > kdim stores A and W with rows kfull long and multiplies only the
  // kdim columns starting at koff: the strided mode software uses to split a
  // long reduction, and to read one attention head out of a qkv tensor.
  // A stride of 0 is sent whenever the rows are contiguous, so the default
  // path is exercised too.
  // GEMM with int16 weights (CTRL.w16), two per word. |A| <= 8191 and
  // |W| <= 2047 keep K <= 128 sums within int32. wstride_mode: 0 = W_STRIDE
  // 0 (contiguous, K*2), 1 = explicit rows twice as wide.
  task automatic run_gemm_w16(input int ndim, input int kdim, input int mdim,
                              input int wstride_mode, input int wsh = 0);
    int mismatches = 0;
    int wrow = wstride_mode ? kdim * 2 : kdim;     // int16 per W row in memory
    $display("--- GEMM W16 N=%0d K=%0d M=%0d%s, weights >>> %0d", ndim, kdim, mdim,
             wstride_mode ? " (strided W rows)" : "", wsh);
    for (int n = 0; n < ndim; n++)
      for (int k = 0; k < kdim; k++)
        poke_a(n, k, kdim, 16'($signed($urandom % 16383) - 8191));
    for (int i = 0; i < mdim * wrow / 2; i++)
      memory.mem[mem_word(W_BASE) + i] = wsh ? {16'($signed($urandom % 16383) - 8191),
                                                16'($signed($urandom % 16383) - 8191)}
                                          : {16'($signed($urandom % 4095) - 2047),
                                             16'($signed($urandom % 4095) - 2047)};
    for (int i = 0; i < mdim * ndim; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'hdead_beef;
    ctrl_extra = 32'h100 | (32'(wsh) << 14);      // CTRL.w16, CTRL.wsh
    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nt = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      run_job(A_BASE + 32'(n0 * kdim * 2), W_BASE, C_BASE + 32'(n0 * 4),
              ndim * 4, kdim, mdim, nt, 0, wstride_mode ? wrow * 2 : 0);
    end
    ctrl_extra = 32'h0;
    for (int m = 0; m < mdim; m++)
      for (int n = 0; n < ndim; n++) begin
        int expected = 0, got;
        for (int k = 0; k < kdim; k++) begin
          int wi = m * wrow + k;
          logic [31:0] ww = memory.mem[mem_word(W_BASE) + (wi >> 1)];
          int w = wi[0] ? int'($signed(ww[31:16])) : int'($signed(ww[15:0]));
          w = w >>> wsh;
          expected += int'(peek_a(n, k, kdim)) * w;
        end
        got = int'(memory.mem[mem_word(C_BASE) + m * ndim + n]);
        checks++;
        if (got !== expected) begin
          if (mismatches < 5)
            $display("  FAIL m=%0d n=%0d: got %0d expected %0d", m, n, got, expected);
          mismatches++;
        end
      end
    if (mismatches) begin
      $display("  %0d/%0d words wrong", mismatches, mdim * ndim);
      errors += mismatches;
    end else
      $display("  ok, %0d words", mdim * ndim);
  endtask

  task automatic run_gemm(input int ndim, input int kdim, input int mdim,
                          input int kfull = 0, input int koff = 0);
    int nt;
    int expected;
    int got;
    int mismatches;
    int a_stride, w_stride;
    logic [31:0] cyc;

    if (kfull == 0) kfull = kdim;
    a_stride = (kfull == kdim) ? 0 : kfull * 2;
    w_stride = (kfull == kdim) ? 0 : kfull;

    if (kfull == kdim)
      $display("--- GEMM N=%0d K=%0d M=%0d", ndim, kdim, mdim);
    else
      $display("--- GEMM N=%0d K=%0d M=%0d  (columns %0d..%0d of %0d-wide rows)",
               ndim, kdim, mdim, koff, koff + kdim - 1, kfull);

    for (int n = 0; n < ndim; n++)
      for (int k = 0; k < kfull; k++)
        poke_a(n, k, kfull, 16'($signed($urandom % 16383) - 8191));
    for (int m = 0; m < mdim; m++)
      for (int k = 0; k < kfull; k++)
        poke_w(m, k, kfull, 8'($signed($urandom % 255) - 127));

    // Poison the output region so a job that writes nothing is not mistaken
    // for a job that writes the right thing.
    for (int i = 0; i < mdim * ndim; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'hdead_beef;

    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      nt = ndim - n0;
      if (nt > int'(NROWS)) nt = NROWS;
      run_job(A_BASE + 32'(n0 * kfull * 2 + koff * 2),
              W_BASE + 32'(koff),
              C_BASE + 32'(n0 * 4),
              ndim * 4, kdim, mdim, nt, a_stride, w_stride);
    end

    bus.get_word(R_CYCLES, cyc);

    mismatches = 0;
    for (int m = 0; m < mdim; m++) begin
      for (int n = 0; n < ndim; n++) begin
        expected = 0;
        for (int k = koff; k < koff + kdim; k++)
          expected += int'(peek_a(n, k, kfull)) * int'(peek_w(m, k, kfull));
        got = int'(memory.mem[mem_word(C_BASE) + m * ndim + n]);
        checks++;
        if (got !== expected) begin
          if (mismatches < 5)
            $display("  FAIL m=%0d n=%0d: got %0d expected %0d", m, n, got, expected);
          mismatches++;
        end
      end
    end

    if (mismatches) begin
      $display("  %0d/%0d words wrong", mismatches, mdim * ndim);
      errors += mismatches;
    end else begin
      $display("  ok, %0d words, last tile took %0d cycles (%0d MACs)",
               mdim * ndim, cyc, nt * kdim * mdim);
    end

    // Per-row statistics of the LAST tile (the job overwrites S_BASE each
    // tile in this tb; software gives every tile its own area).
    if (stats_addr != 0) begin
      int n0_last = ((ndim - 1) / NROWS) * NROWS;
      int sbad = 0;
      for (int m = 0; m < mdim; m++) begin
        int mx = -2147483647 - 1, mn = 2147483647, v;
        for (int n = n0_last; n < ndim; n++) begin
          v = int'(memory.mem[mem_word(C_BASE) + m * ndim + n]);
          if (v > mx) mx = v;
          if (v < mn) mn = v;
        end
        checks += 2;
        if (int'(memory.mem[mem_word(S_BASE) + 2*m]) !== mx ||
            int'(memory.mem[mem_word(S_BASE) + 2*m + 1]) !== mn) begin
          if (sbad < 3)
            $display("  FAIL stats m=%0d: got {%0d,%0d} expected {%0d,%0d}", m,
                     int'(memory.mem[mem_word(S_BASE) + 2*m]),
                     int'(memory.mem[mem_word(S_BASE) + 2*m + 1]), mx, mn);
          sbad++;
        end
      end
      if (sbad) errors += sbad;
      else $display("  stats ok for %0d rows", mdim);
    end
  endtask

  // Requantisation job(s) over the acc matrix left in C_BASE by run_gemm:
  // out[n][m] = sat14((acc[m][n] * mult[m] + 2^(sh[m]-1)) >> sh[m] + bias[m]),
  // chunked as the driver chunks it (<= NROWS columns, <= KWORDS rows).
  // Convolution through gather mode: an h x w x C int16 image (NHWC) at
  // I_BASE, a k x k conv with the given stride and padding, M output channels
  // with weights W[m][pos*C + c] (pos = ky*k + kx). The reference builds the
  // im2col matrix in the testbench and multiplies. Kernel positions are split
  // into jobs of kchunk positions each (K per job = kchunk*C), partial sums
  // added here as the driver does.
  task automatic run_conv(input int h, input int w, input int C, input int k,
                          input int stride, input int pad, input int mdim,
                          input int kchunk);
    int oh = (h + 2*pad - k) / stride + 1;
    int ow = (w + 2*pad - k) / stride + 1;
    int ndim = oh * ow;
    int kfull = k * k * C;
    int mismatches = 0;
    logic [31:0] st, cyc;
    longint total_cyc = 0;
    int guard;
    $display("--- CONV %0dx%0dx%0d k=%0d s=%0d p=%0d -> %0dx%0d, M=%0d, K=%0d in chunks of %0d positions%s%s",
             h, w, C, k, stride, pad, oh, ow, mdim, kfull, kchunk,
             (ctrl_extra & 32'h800) ? ", tap reuse" : "", (ctrl_extra & 32'h2000) ? ", ReLU" : "");

    // image and weights
    for (int i = 0; i < h*w*C/2; i++)
      memory.mem[mem_word(I_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
    for (int m = 0; m < mdim; m++)
      for (int kk = 0; kk < kfull; kk++)
        poke_w(m, kk, kfull, 8'($signed($urandom % 255) - 127));
    for (int i = 0; i < mdim * ndim; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'hdead_beef;

    // accumulate over position chunks: first chunk to C_BASE, later ones
    // to O_BASE and added into C_BASE by the tb (int32 words)
    for (int p0 = 0; p0 < k*k; p0 += kchunk) begin
      int pc = (k*k - p0 > kchunk) ? kchunk : k*k - p0;
      logic [31:0] cbase = (p0 == 0) ? C_BASE : O_BASE;
      for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
        int nt = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
        bus.put_word(R_G_ADDR,   I_BASE);
        bus.put_word(R_G_GEOM,   {16'(h), 16'(w)});
        bus.put_word(R_G_CHAN,   {16'(ow), 16'(C)});
        bus.put_word(R_G_CONV,   {4'd0, 8'(pc), 4'((p0 % k)), 4'((p0 / k)), 4'(pad), 4'(stride), 4'(k)});
        bus.put_word(R_G_START,  {16'(n0 / ow), 16'(n0 % ow)});
        bus.put_word(R_W_ADDR,   W_BASE + 32'(p0 * C));
        bus.put_word(R_W_STRIDE, kfull);
        bus.put_word(R_A_STRIDE, 0);
        bus.put_word(R_S_ADDR,   0);
        bus.put_word(R_C_ADDR,   cbase + 32'(n0 * 4));
        bus.put_word(R_C_STRIDE, ndim * 4);
        bus.put_word(R_K_LEN,    pc * C);
        bus.put_word(R_M_LEN,    mdim);
        bus.put_word(R_N_ROWS,   nt);
        bus.put_word(R_CTRL,     32'h5 | ctrl_extra);      // start | gather
        guard = 0;
        forever begin
          bus.get_word(R_STATUS, st);
          if (!(st & 32'h1)) break;
          if (++guard > 400000) begin
            $display("FAIL: gather job did not finish (status=0x%08x)", st);
            errors++;
            return;
          end
        end
        bus.get_word(R_CYCLES, cyc);
        total_cyc += cyc;
      end
      if (p0 != 0)
        for (int i = 0; i < mdim * ndim; i++)
          memory.mem[mem_word(C_BASE) + i] = memory.mem[mem_word(C_BASE) + i]
                                            + memory.mem[mem_word(O_BASE) + i];
    end

    // reference
    for (int m = 0; m < mdim; m++) begin
      for (int n = 0; n < ndim; n++) begin
        int oy = n / ow, ox = n % ow;
        int expected = 0;
        for (int ky = 0; ky < k; ky++)
          for (int kx = 0; kx < k; kx++) begin
            int iy = oy*stride + ky - pad, ix = ox*stride + kx - pad;
            if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
            for (int c = 0; c < C; c++) begin
              int e = (iy*w + ix)*C + c;
              logic [31:0] wd = memory.mem[mem_word(I_BASE) + (e >> 1)];
              int a = e[0] ? int'($signed(wd[31:16])) : int'($signed(wd[15:0]));
              if ((ctrl_extra & 32'h2000) && a < 0) a = 0;   // CTRL.grelu
              expected += a * int'(peek_w(m, (ky*k + kx)*C + c, kfull));
            end
          end
        checks++;
        if (int'(memory.mem[mem_word(C_BASE) + m*ndim + n]) !== expected) begin
          if (mismatches < 5)
            $display("  FAIL m=%0d n=%0d: got %0d expected %0d", m, n,
                     int'(memory.mem[mem_word(C_BASE) + m*ndim + n]), expected);
          mismatches++;
        end
      end
    end
    if (mismatches) begin
      $display("  %0d/%0d words wrong", mismatches, mdim * ndim);
      errors += mismatches;
    end else
      $display("  ok, %0d words, %0d cycles", mdim * ndim, total_cyc);
  endtask

  // apply_multiplier as the C code does it: (v*mult + 2^(sh-1)) >> sh
  function automatic longint apply_mult(input longint v, input longint mult, input int sh);
    longint r = v * mult;
    if (sh > 0) r += 64'sd1 <<< (sh - 1);
    return r >>> sh;
  endfunction
  function automatic int sat14(input longint v);
    return (v > 8191) ? 8191 : (v < -8191) ? -8191 : int'(v);
  endfunction

  // Requantisation with the epilogue: out = sat14(apply(x, mx, sx) +
  // apply(h, mh, sh)) with h the plain requantised value, optionally ReLU.
  // mode: 0 = requant only + relu, 1 = add, 2 = add + relu. Chunks of at
  // most 512 rows, as the add mode requires.
  // The interpolating lookup table (CTRL.lutint): 256 words, word i =
  // {L[i+1], L[i]}; out = L[i] + ((L[i+1] - L[i]) * f >>> 6) for u = h + 8192,
  // i = u >> 6, f = u & 63. The first job loads the table, the second uses it.

  // Depthwise convolution (CTRL.dw): output channel m = input channel m,
  // M = C, k x k taps. Weight row m holds (w_j, 0) int8 pairs, the tap count
  // rounded up to even with a zero tap; row stride wstride bytes.
  // G_PITCH for the next run_dwconv: channels per pixel in memory (0 = C);
  // the job then reads channels 2 .. 2 + C - 1
  int pitch_tb = 0;

  task automatic run_dwconv(input int h, input int w, input int C, input int k,
                            input int stride, input int pad);
    int P = pitch_tb ? pitch_tb : C;
    int c0 = pitch_tb ? 2 : 0;
    int oh = (h + 2*pad - k) / stride + 1;
    int ow = (w + 2*pad - k) / stride + 1;
    int ndim = oh * ow;
    int taps = k * k;
    int kd = 2 * (taps + taps % 2);        // weight bytes per row
    int mismatches = 0;
    logic [31:0] st, cyc;
    longint total_cyc = 0;
    int guard;
    $display("--- DWCONV %0dx%0dx%0d k=%0d s=%0d p=%0d -> %0dx%0d%s%s", h, w, C, k, stride, pad,
             oh, ow, (ctrl_extra & 32'h2000) ? ", ReLU" : "", pitch_tb ? ", pitch" : "");
    for (int i = 0; i < h*w*P/2 + 2; i++)
      memory.mem[mem_word(I_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
    for (int m = 0; m < C; m++)
      for (int j = 0; j < kd / 2; j++) begin
        poke_w(m, 2*j, kd, (j < taps) ? 8'($signed($urandom % 255) - 127) : 8'd0);
        poke_w(m, 2*j + 1, kd, 8'd0);
      end
    for (int i = 0; i < C * ndim; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'hdead_beef;
    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nt = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      bus.put_word(R_G_ADDR,   I_BASE + 32'(c0 * 2));
      bus.put_word(R_G_PITCH,  pitch_tb);
      bus.put_word(R_G_GEOM,   {16'(h), 16'(w)});
      bus.put_word(R_G_CHAN,   {16'(ow), 16'(C)});
      bus.put_word(R_G_CONV,   {4'd0, 8'(taps), 4'd0, 4'd0, 4'(pad), 4'(stride), 4'(k)});
      bus.put_word(R_G_START,  {16'(n0 / ow), 16'(n0 % ow)});
      bus.put_word(R_W_ADDR,   W_BASE);
      bus.put_word(R_W_STRIDE, kd);
      bus.put_word(R_A_STRIDE, 0);
      bus.put_word(R_S_ADDR,   0);
      bus.put_word(R_C_ADDR,   C_BASE + 32'(n0 * 4));
      bus.put_word(R_C_STRIDE, ndim * 4);
      bus.put_word(R_K_LEN,    taps * C);
      bus.put_word(R_M_LEN,    C);
      bus.put_word(R_N_ROWS,   nt);
      bus.put_word(R_CTRL,     32'h4000_0005 | ctrl_extra);   // start | gather | dw
      guard = 0;
      forever begin
        bus.get_word(R_STATUS, st);
        if (!(st & 32'h1)) break;
        if (++guard > 400000) begin
          $display("FAIL: dw job did not finish (status=0x%08x)", st);
          errors++;
          return;
        end
      end
      bus.get_word(R_CYCLES, cyc);
      total_cyc += cyc;
    end
    for (int m = 0; m < C; m++)
      for (int n = 0; n < ndim; n++) begin
        int oy = n / ow, ox = n % ow;
        int expected = 0;
        for (int ky = 0; ky < k; ky++)
          for (int kx = 0; kx < k; kx++) begin
            int iy = oy*stride + ky - pad, ix = ox*stride + kx - pad;
            int e;
            logic [31:0] wd;
            int a;
            if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
            e = (iy*w + ix)*P + c0 + m;
            wd = memory.mem[mem_word(I_BASE) + (e >> 1)];
            a = e[0] ? int'($signed(wd[31:16])) : int'($signed(wd[15:0]));
            if ((ctrl_extra & 32'h2000) && a < 0) a = 0;
            expected += a * int'(peek_w(m, 2*(ky*k + kx), kd));
          end
        checks++;
        if (int'(memory.mem[mem_word(C_BASE) + m*ndim + n]) !== expected) begin
          if (mismatches < 5)
            $display("  FAIL m=%0d n=%0d: got %0d expected %0d", m, n,
                     int'(memory.mem[mem_word(C_BASE) + m*ndim + n]), expected);
          mismatches++;
        end
      end
    if (mismatches) begin
      $display("  %0d/%0d words wrong", mismatches, C * ndim);
      errors += mismatches;
    end else
      $display("  ok, %0d words, %0d cycles", C * ndim, total_cyc);
  endtask

  task automatic run_requant_lutint(input int ndim, input int mdim, input int relu);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    $display("--- REQUANT+LUTINT%s N=%0d M=%0d", relu ? "+RELU" : "", ndim, mdim);
    for (int i = 0; i < 256; i++)
      memory.mem[mem_word(L_BASE) + i] = $urandom;
    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      memory.mem[mem_word(P_BASE) + 3*m + 1] = 36 + ($urandom % 6);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
    end
    for (int pass = 0; pass < 2; pass++) begin
      for (int i = 0; i < ndim * mdim / 2; i++)
        memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
      for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
        int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
        bus.put_word(R_A_ADDR,   C_BASE + 32'(n0 * 4));
        bus.put_word(R_A_STRIDE, ndim * 4);
        bus.put_word(R_P_ADDR,   P_BASE);
        bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2));
        bus.put_word(R_C_STRIDE, mdim * 2);
        bus.put_word(R_LUT_ADDR, L_BASE);
        bus.put_word(R_M_LEN,    mdim);
        bus.put_word(R_N_ROWS,   nc);
        bus.put_word(R_CTRL,     32'h3 | 32'h20 | ((pass == 0 && n0 == 0) ? 32'h40 : 0)
                                 | 32'h4_0000 | (relu ? 32'h10 : 0));
        guard = 0;
        forever begin
          bus.get_word(R_STATUS, st);
          if (!(st & 32'h1)) break;
          if (++guard > 200000) begin
            $display("FAIL: interpolating-table job did not finish (status=0x%08x)", st);
            errors++;
            return;
          end
        end
      end
      for (int n = 0; n < ndim; n++)
        for (int m = 0; m < mdim; m++) begin
          longint acc  = longint'(int'(memory.mem[mem_word(C_BASE) + m * ndim + n]));
          longint mult = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m]));
          int     sh   = int'(memory.mem[mem_word(P_BASE) + 3*m + 1]);
          longint bias = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m + 2]));
          int     h    = sat14(apply_mult(acc, mult, sh) + bias);
          int     u, e, lo, hi, got, idx;
          logic [31:0] tw, w;
          if (relu && h < 0) h = 0;
          u  = h + 8192;
          tw = memory.mem[mem_word(L_BASE) + (u >> 6)];
          lo = int'($signed(tw[15:0]));
          hi = int'($signed(tw[31:16]));
          e  = lo + (((hi - lo) * (u & 63)) >>> 6);
          idx = n * mdim + m;
          w   = memory.mem[mem_word(O_BASE) + (idx >> 1)];
          got = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
          checks++;
          if (got !== e) begin
            if (mismatches < 5)
              $display("  FAIL pass %0d n=%0d m=%0d: got %0d expected %0d (h=%0d)", pass, n, m, got, e, h);
            mismatches++;
          end
        end
    end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs, loaded and reused", 2 * ndim * mdim);
  endtask

  // LERP job (CTRL.lerp): two rows of K int16, stride_words apart, out
  // word j = per lane t + (((b - t) * w) >>> 8)
  task automatic run_lerp(input int kdim, input int stride_words, input int w);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    $display("--- LERP K=%0d stride=%0d words w=%0d", kdim, stride_words, w);
    for (int i = 0; i < kdim / 2 + stride_words; i++)
      memory.mem[mem_word(A_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
    for (int i = 0; i < kdim / 2 + 4; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'hdead_beef;
    bus.put_word(R_A_ADDR,   A_BASE);
    bus.put_word(R_A_STRIDE, stride_words * 4);
    bus.put_word(R_W_ADDR,   A_BASE);        // an older block would run a small GEMM
    bus.put_word(R_W_STRIDE, 0);
    bus.put_word(R_C_ADDR,   C_BASE);
    bus.put_word(R_C_STRIDE, 0);
    bus.put_word(R_S_ADDR,   0);
    bus.put_word(R_K_LEN,    kdim);
    bus.put_word(R_M_LEN,    1);
    bus.put_word(R_N_ROWS,   2);
    bus.put_word(R_ADD_MX,   w);
    bus.put_word(R_CTRL,     32'h1 | 32'h8_0000);
    guard = 0;
    forever begin
      bus.get_word(R_STATUS, st);
      if (!(st & 32'h1)) break;
      if (++guard > 200000) begin
        $display("FAIL: LERP job did not finish (status=0x%08x)", st);
        errors++;
        return;
      end
    end
    for (int j = 0; j < kdim / 2; j++) begin
      logic [31:0] tw = memory.mem[mem_word(A_BASE) + j];
      logic [31:0] bw = memory.mem[mem_word(A_BASE) + j + stride_words];
      logic [31:0] ow = memory.mem[mem_word(C_BASE) + j];
      for (int l = 0; l < 2; l++) begin
        int t = l ? int'($signed(tw[31:16])) : int'($signed(tw[15:0]));
        int b = l ? int'($signed(bw[31:16])) : int'($signed(bw[15:0]));
        int got = l ? int'($signed(ow[31:16])) : int'($signed(ow[15:0]));
        int e = (t * (256 - w) + b * w) >>> 8;
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL word %0d lane %0d: got %0d expected %0d (t=%0d b=%0d)", j, l, got, e, t, b);
          mismatches++;
        end
      end
    end
    if (memory.mem[mem_word(C_BASE) + kdim / 2] !== 32'hdead_beef) begin
      $display("  FAIL: a word past the end was written");
      mismatches++;
    end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", kdim);
  endtask

  // RQ_CLAMP for the next run_requant_epi: the upper limit, -1 = off
  int clamp_tb = -1;

  task automatic run_requant_epi(input int ndim, input int mdim, input int mode);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    longint mx = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    longint mh = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    int sx = 31 + ($urandom % 2), shh = 31 + ($urandom % 2);   // factors near 1/2..1
    int add = (mode != 0), relu = (mode != 1);
    $display("--- REQUANT+%s%s N=%0d M=%0d%s", add ? "ADD" : "", relu ? "+RELU" : "", ndim, mdim,
             (clamp_tb >= 0) ? ", clamp" : "");

    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      memory.mem[mem_word(P_BASE) + 3*m + 1] = 36 + ($urandom % 6);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
    end
    for (int i = 0; i < ndim * mdim / 2; i++) begin
      memory.mem[mem_word(X_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    end

    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      for (int m0 = 0; m0 < mdim; m0 += 512) begin
        int mc = (mdim - m0 > 512) ? 512 : mdim - m0;
        bus.put_word(R_A_ADDR,   C_BASE + 32'((m0 * ndim + n0) * 4));
        bus.put_word(R_A_STRIDE, ndim * 4);
        bus.put_word(R_P_ADDR,   P_BASE + 32'(m0 * 12));
        bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2 + m0 * 2));
        bus.put_word(R_X_ADDR,   X_BASE + 32'(n0 * mdim * 2 + m0 * 2));
        bus.put_word(R_C_STRIDE, mdim * 2);
        bus.put_word(R_ADD_MX,   32'(mx));
        bus.put_word(R_ADD_MH,   32'(mh));
        bus.put_word(R_ADD_SH,   {18'd0, 6'(shh), 2'd0, 6'(sx)});
        bus.put_word(R_M_LEN,    mc);
        bus.put_word(R_N_ROWS,   nc);
        if (clamp_tb >= 0) bus.put_word(R_RQ_CLAMP, 32'h1_0000 | clamp_tb);
        bus.put_word(R_CTRL,     32'h3 | (add ? 32'h8 : 0) | (relu ? 32'h10 : 0));
        if (clamp_tb >= 0) bus.put_word(R_RQ_CLAMP, 0);
        guard = 0;
        forever begin
          bus.get_word(R_STATUS, st);
          if (!(st & 32'h1)) break;
          if (++guard > 200000) begin
            $display("FAIL: epilogue job did not finish (status=0x%08x)", st);
            errors++;
            return;
          end
        end
      end
    end

    for (int n = 0; n < ndim; n++) begin
      for (int m = 0; m < mdim; m++) begin
        longint acc  = longint'(int'(memory.mem[mem_word(C_BASE) + m * ndim + n]));
        longint mult = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m]));
        int     sh   = int'(memory.mem[mem_word(P_BASE) + 3*m + 1]);
        longint bias = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m + 2]));
        int     idx  = n * mdim + m;
        logic [31:0] xw = memory.mem[mem_word(X_BASE) + (idx >> 1)];
        longint x    = idx[0] ? longint'($signed(xw[31:16])) : longint'($signed(xw[15:0]));
        int     h    = sat14(apply_mult(acc, mult, sh) + bias);
        int     e    = add ? sat14(longint'(int'(apply_mult(x, mx, sx))) +
                               longint'(int'(apply_mult(h, mh, shh)))) : h;
        logic [31:0] w;
        int     got;
        if (relu && e < 0) e = 0;
        if (clamp_tb >= 0 && e > clamp_tb) e = clamp_tb;
        w   = memory.mem[mem_word(O_BASE) + (idx >> 1)];
        got = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL n=%0d m=%0d: got %0d expected %0d (h=%0d x=%0d)", n, m, got, e, h, x);
          mismatches++;
        end
      end
    end
    if (mismatches) begin
      $display("  %0d/%0d outputs wrong", mismatches, ndim * mdim);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", ndim * mdim);
  endtask

  // Requantisation with the lookup table: out = LUT[e + 8192], e the value
  // after the optional add and ReLU. The table is random; the first job
  // loads it (CTRL.lut_load), the later chunks reuse it. Chunks of 256 rows
  // so the reuse is exercised.
  task automatic run_requant_lut(input int ndim, input int mdim, input int add, input int relu);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    int first = 1;
    longint mx = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    longint mh = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    int sx = 31 + ($urandom % 2), shh = 31 + ($urandom % 2);
    $display("--- REQUANT+LUT%s%s N=%0d M=%0d", add ? "+ADD" : "", relu ? "+RELU" : "", ndim, mdim);

    for (int i = 0; i < 8192; i++)
      memory.mem[mem_word(L_BASE) + i] = $urandom;
    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      memory.mem[mem_word(P_BASE) + 3*m + 1] = 36 + ($urandom % 6);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
    end
    for (int i = 0; i < ndim * mdim / 2; i++) begin
      memory.mem[mem_word(X_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    end

    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      for (int m0 = 0; m0 < mdim; m0 += 256) begin
        int mc = (mdim - m0 > 256) ? 256 : mdim - m0;
        bus.put_word(R_A_ADDR,   C_BASE + 32'((m0 * ndim + n0) * 4));
        bus.put_word(R_A_STRIDE, ndim * 4);
        bus.put_word(R_P_ADDR,   P_BASE + 32'(m0 * 12));
        bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2 + m0 * 2));
        bus.put_word(R_X_ADDR,   X_BASE + 32'(n0 * mdim * 2 + m0 * 2));
        bus.put_word(R_C_STRIDE, mdim * 2);
        bus.put_word(R_ADD_MX,   32'(mx));
        bus.put_word(R_ADD_MH,   32'(mh));
        bus.put_word(R_ADD_SH,   {18'd0, 6'(shh), 2'd0, 6'(sx)});
        bus.put_word(R_LUT_ADDR, L_BASE);
        bus.put_word(R_M_LEN,    mc);
        bus.put_word(R_N_ROWS,   nc);
        bus.put_word(R_CTRL,     32'h3 | (add ? 32'h8 : 0) | (relu ? 32'h10 : 0)
                               | 32'h20 | (first ? 32'h40 : 0));
        first = 0;
        guard = 0;
        forever begin
          bus.get_word(R_STATUS, st);
          if (!(st & 32'h1)) break;
          if (++guard > 400000) begin
            $display("FAIL: lookup-table job did not finish (status=0x%08x)", st);
            errors++;
            return;
          end
        end
      end
    end

    for (int n = 0; n < ndim; n++) begin
      for (int m = 0; m < mdim; m++) begin
        longint acc  = longint'(int'(memory.mem[mem_word(C_BASE) + m * ndim + n]));
        longint mult = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m]));
        int     sh   = int'(memory.mem[mem_word(P_BASE) + 3*m + 1]);
        longint bias = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m + 2]));
        int     idx  = n * mdim + m;
        logic [31:0] xw = memory.mem[mem_word(X_BASE) + (idx >> 1)];
        longint x    = idx[0] ? longint'($signed(xw[31:16])) : longint'($signed(xw[15:0]));
        int     h    = sat14(apply_mult(acc, mult, sh) + bias);
        int     e    = add ? sat14(longint'(int'(apply_mult(x, mx, sx))) +
                               longint'(int'(apply_mult(h, mh, shh)))) : h;
        int     li;
        logic [31:0] lw, w;
        int     got;
        if (relu && e < 0) e = 0;
        li  = e + 8192;
        lw  = memory.mem[mem_word(L_BASE) + (li >> 1)];
        e   = li[0] ? int'($signed(lw[31:16])) : int'($signed(lw[15:0]));
        w   = memory.mem[mem_word(O_BASE) + (idx >> 1)];
        got = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL n=%0d m=%0d: got %0d expected %0d", n, m, got, e);
          mismatches++;
        end
      end
    end
    if (mismatches) begin
      $display("  %0d/%0d outputs wrong", mismatches, ndim * mdim);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", ndim * mdim);
  endtask

  // Requantisation over int16 input (CTRL.a16): acc[m][n] int16, rows of
  // ndim int16 (ndim even), optionally with the lookup table too.
  task automatic run_requant_a16(input int ndim, input int mdim, input int lut);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    localparam logic [31:0] H_BASE = 32'h8018_0000;   // int16 input
    $display("--- REQUANT A16%s N=%0d M=%0d", lut ? "+LUT" : "", ndim, mdim);
    for (int i = 0; i < ndim * mdim / 2; i++) begin
      memory.mem[mem_word(H_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    end
    if (lut)
      for (int i = 0; i < 8192; i++)
        memory.mem[mem_word(L_BASE) + i] = $urandom;
    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = ($urandom % 2) ? 32'h4000_0000 + ($urandom % 32'h3fff_ffff)
                                                             : -(32'h4000_0000 + ($urandom % 32'h3fff_ffff));
      memory.mem[mem_word(P_BASE) + 3*m + 1] = 30 + ($urandom % 6);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
    end
    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      for (int m0 = 0; m0 < mdim; m0 += 256) begin
        int mc = (mdim - m0 > 256) ? 256 : mdim - m0;
        bus.put_word(R_A_ADDR,   H_BASE + 32'((m0 * ndim + n0) * 2));
        bus.put_word(R_A_STRIDE, ndim * 2);
        bus.put_word(R_P_ADDR,   P_BASE + 32'(m0 * 12));
        bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2 + m0 * 2));
        bus.put_word(R_C_STRIDE, mdim * 2);
        bus.put_word(R_LUT_ADDR, L_BASE);
        bus.put_word(R_M_LEN,    mc);
        bus.put_word(R_N_ROWS,   nc);
        bus.put_word(R_CTRL,     32'h83 | (lut ? 32'h60 : 0));
        guard = 0;
        forever begin
          bus.get_word(R_STATUS, st);
          if (!(st & 32'h1)) break;
          if (++guard > 400000) begin
            $display("FAIL: A16 job did not finish (status=0x%08x)", st);
            errors++;
            return;
          end
        end
      end
    end
    for (int n = 0; n < ndim; n++) begin
      for (int m = 0; m < mdim; m++) begin
        int     ai   = m * ndim + n;
        logic [31:0] aw = memory.mem[mem_word(H_BASE) + (ai >> 1)];
        longint acc  = ai[0] ? longint'($signed(aw[31:16])) : longint'($signed(aw[15:0]));
        longint mult = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m]));
        int     sh   = int'(memory.mem[mem_word(P_BASE) + 3*m + 1]);
        longint bias = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m + 2]));
        int     idx  = n * mdim + m;
        int     e    = sat14(apply_mult(acc, mult, sh) + bias);
        logic [31:0] w, lw;
        int     got;
        if (lut) begin
          lw = memory.mem[mem_word(L_BASE) + ((e + 8192) >> 1)];
          e  = ((e + 8192) & 1) ? int'($signed(lw[31:16])) : int'($signed(lw[15:0]));
        end
        w   = memory.mem[mem_word(O_BASE) + (idx >> 1)];
        got = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL n=%0d m=%0d: got %0d expected %0d", n, m, got, e);
          mismatches++;
        end
      end
    end
    if (mismatches) begin
      $display("  %0d/%0d outputs wrong", mismatches, ndim * mdim);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", ndim * mdim);
  endtask

  // Output row statistics (CTRL.ostats) on an int16-input job, optionally
  // with ReLU and the table: each output row n's {max, min} at S_BASE + n*4
  // for every n-tile (checked per tile, since each tile rewrites S_BASE).
  task automatic run_requant_ostats(input int ndim, input int mdim, input int relu, input int lut,
                                    input int osums = 0);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    localparam logic [31:0] H_BASE = 32'h8018_0000;
    int wpr = osums ? 4 : 1;               // statistics words per row
    $display("--- REQUANT OSTATS%s%s%s N=%0d M=%0d", relu ? "+RELU" : "", lut ? "+LUT" : "",
             osums ? "+SUMS" : "", ndim, mdim);
    for (int i = 0; i < ndim * mdim / 2; i++)
      memory.mem[mem_word(H_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
    if (lut)
      for (int i = 0; i < 8192; i++)
        memory.mem[mem_word(L_BASE) + i] = $urandom;
    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      memory.mem[mem_word(P_BASE) + 3*m + 1] = 30 + ($urandom % 4);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
    end
    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      for (int i = 0; i < nc * wpr + 4; i++) memory.mem[mem_word(S_BASE) + i] = 32'hdead_beef;
      bus.put_word(R_A_ADDR,   H_BASE + 32'(n0 * 2));
      bus.put_word(R_A_STRIDE, ndim * 2);
      bus.put_word(R_P_ADDR,   P_BASE);
      bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2));
      bus.put_word(R_C_STRIDE, mdim * 2);
      bus.put_word(R_S_ADDR,   S_BASE);
      bus.put_word(R_LUT_ADDR, L_BASE);
      bus.put_word(R_M_LEN,    mdim);
      bus.put_word(R_N_ROWS,   nc);
      bus.put_word(R_CTRL,     32'h283 | (relu ? 32'h10 : 0) | (lut ? 32'h60 : 0)
                               | (osums ? 32'h1000 : 0));
      guard = 0;
      forever begin
        bus.get_word(R_STATUS, st);
        if (!(st & 32'h1)) break;
        if (++guard > 400000) begin
          $display("FAIL: statistics job did not finish (status=0x%08x)", st);
          errors++;
          return;
        end
      end
      for (int n = n0; n < n0 + nc; n++) begin
        int mx = -32768, mn = 32767;
        int sum = 0;
        longint sq = 0;
        logic [31:0] sw;
        for (int m = 0; m < mdim; m++) begin
          int idx = n * mdim + m;
          logic [31:0] w = memory.mem[mem_word(O_BASE) + (idx >> 1)];
          int v = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
          if (v > mx) mx = v;
          if (v < mn) mn = v;
          sum += v;
          sq  += longint'(v) * longint'(v);
        end
        sw = memory.mem[mem_word(S_BASE) + (n - n0) * wpr];
        checks++;
        if (int'($signed(sw[31:16])) !== mx || int'($signed(sw[15:0])) !== mn) begin
          if (mismatches < 5)
            $display("  FAIL row %0d: got {%0d,%0d} expected {%0d,%0d}", n,
                     int'($signed(sw[31:16])), int'($signed(sw[15:0])), mx, mn);
          mismatches++;
        end
        if (osums) begin
          logic [31:0] s1, s2, s3;
          s1 = memory.mem[mem_word(S_BASE) + (n - n0) * 4 + 1];
          s2 = memory.mem[mem_word(S_BASE) + (n - n0) * 4 + 2];
          s3 = memory.mem[mem_word(S_BASE) + (n - n0) * 4 + 3];
          checks += 3;
          if (int'(s1) !== sum || {s3, s2} !== 64'(sq)) begin
            if (mismatches < 5)
              $display("  FAIL row %0d sums: got %0d, %0d expected %0d, %0d", n,
                       int'(s1), {s3, s2}, sum, sq);
            mismatches++;
          end
        end
      end
      if (memory.mem[mem_word(S_BASE) + nc * wpr] !== 32'hdead_beef) begin
        $display("  FAIL: a statistics word past the end was written");
        mismatches++;
      end
    end
    bus.put_word(R_S_ADDR, 0);
    if (mismatches) begin
      $display("  %0d rows wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d rows", ndim);
  endtask

  // GEMM into the result RAM (CTRL.onchip), then its requantisation from
  // there: nothing of the int32 result goes through memory, only the
  // statistics. Chunks of 256 rows, one n-tile (ndim <= NROWS).
  task automatic run_onchip(input int ndim, input int kdim, input int mdim);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    $display("--- ONCHIP GEMM+REQUANT N=%0d K=%0d M=%0d", ndim, kdim, mdim);
    for (int n = 0; n < ndim; n++)
      for (int k = 0; k < kdim; k++)
        poke_a(n, k, kdim, 16'($signed($urandom % 16383) - 8191));
    for (int m = 0; m < mdim; m++)
      for (int k = 0; k < kdim; k++)
        poke_w(m, k, kdim, 8'($signed($urandom % 255) - 127));
    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      memory.mem[mem_word(P_BASE) + 3*m + 1] = 44 + ($urandom % 4);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
      memory.mem[mem_word(S_BASE) + 2*m]     = 32'hdead_beef;
    end
    for (int i = 0; i < ndim * mdim / 2; i++)
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    for (int i = 0; i < ndim * mdim; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'h1234_5678;      // must stay untouched
    // the GEMM: C_ADDR/C_STRIDE in words of the result RAM
    stats_addr = S_BASE;
    ctrl_extra = 32'h400;
    run_job(A_BASE, W_BASE, 0, ndim, kdim, mdim, ndim, 0, 0);
    ctrl_extra = 32'h0;
    stats_addr = 0;
    // the requantisation: A_ADDR/A_STRIDE in words of the result RAM
    for (int m0 = 0; m0 < mdim; m0 += 256) begin
      int mc = (mdim - m0 > 256) ? 256 : mdim - m0;
      bus.put_word(R_A_ADDR,   m0 * ndim);
      bus.put_word(R_A_STRIDE, ndim);
      bus.put_word(R_P_ADDR,   P_BASE + 32'(m0 * 12));
      bus.put_word(R_C_ADDR,   O_BASE + 32'(m0 * 2));
      bus.put_word(R_C_STRIDE, mdim * 2);
      bus.put_word(R_S_ADDR,   0);
      bus.put_word(R_M_LEN,    mc);
      bus.put_word(R_N_ROWS,   ndim);
      bus.put_word(R_CTRL,     32'h403);
      guard = 0;
      forever begin
        bus.get_word(R_STATUS, st);
        if (!(st & 32'h1)) break;
        if (++guard > 400000) begin
          $display("FAIL: on-chip requant did not finish (status=0x%08x)", st);
          errors++;
          return;
        end
      end
    end
    for (int m = 0; m < mdim; m++) begin
      int mx = -2147483647 - 1, mn = 2147483647;
      for (int n = 0; n < ndim; n++) begin
        int acc = 0, idx = n * mdim + m, e, got;
        logic [31:0] w;
        for (int k = 0; k < kdim; k++)
          acc += int'(peek_a(n, k, kdim)) * int'(peek_w(m, k, kdim));
        if (acc > mx) mx = acc;
        if (acc < mn) mn = acc;
        e = sat14(apply_mult(longint'(acc), longint'(int'(memory.mem[mem_word(P_BASE) + 3*m])),
                             int'(memory.mem[mem_word(P_BASE) + 3*m + 1]))
                  + longint'(int'(memory.mem[mem_word(P_BASE) + 3*m + 2])));
        w = memory.mem[mem_word(O_BASE) + (idx >> 1)];
        got = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL n=%0d m=%0d: got %0d expected %0d (acc %0d)", n, m, got, e, acc);
          mismatches++;
        end
      end
      checks += 2;
      if (int'(memory.mem[mem_word(S_BASE) + 2*m]) !== mx || int'(memory.mem[mem_word(S_BASE) + 2*m + 1]) !== mn)
        mismatches++;
    end
    for (int i = 0; i < ndim * mdim; i++)
      if (memory.mem[mem_word(C_BASE) + i] !== 32'h1234_5678) begin
        mismatches++;
        break;
      end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs, statistics, memory untouched", ndim * mdim);
  endtask

  task automatic run_requant(input int ndim, input int mdim, input int sh_min = 33);
    int mismatches = 0;
    logic [31:0] st;
    int guard;
    $display("--- REQUANT N=%0d M=%0d", ndim, mdim);

    // parameter table: mult in [2^30, 2^31), shift 33..44, small bias
    for (int m = 0; m < mdim; m++) begin
      memory.mem[mem_word(P_BASE) + 3*m]     = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      memory.mem[mem_word(P_BASE) + 3*m + 1] = sh_min + ($urandom % 12);
      memory.mem[mem_word(P_BASE) + 3*m + 2] = 32'($signed($urandom % 2001) - 1000);
    end
    for (int i = 0; i < ndim * mdim / 2; i++)
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;

    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      for (int m0 = 0; m0 < mdim; m0 += 1024) begin
        int mc = (mdim - m0 > 1024) ? 1024 : mdim - m0;
        bus.put_word(R_A_ADDR,   C_BASE + 32'((m0 * ndim + n0) * 4));
        bus.put_word(R_A_STRIDE, ndim * 4);
        bus.put_word(R_P_ADDR,   P_BASE + 32'(m0 * 12));
        bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2 + m0 * 2));
        bus.put_word(R_C_STRIDE, mdim * 2);
        bus.put_word(R_M_LEN,    mc);
        bus.put_word(R_N_ROWS,   nc);
        bus.put_word(R_CTRL,     32'h3);
        guard = 0;
        forever begin
          bus.get_word(R_STATUS, st);
          if (!(st & 32'h1)) break;
          if (++guard > 200000) begin
            $display("FAIL: requant job did not finish (status=0x%08x)", st);
            errors++;
            return;
          end
        end
      end
    end

    for (int n = 0; n < ndim; n++) begin
      for (int m = 0; m < mdim; m++) begin
        longint acc  = longint'(int'(memory.mem[mem_word(C_BASE) + m * ndim + n]));
        longint mult = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m]));
        int     sh   = int'(memory.mem[mem_word(P_BASE) + 3*m + 1]);
        longint bias = longint'(int'(memory.mem[mem_word(P_BASE) + 3*m + 2]));
        longint r    = ((acc * mult + (64'sd1 << (sh - 1))) >>> sh) + bias;
        int     e    = (r > 8191) ? 8191 : (r < -8191) ? -8191 : int'(r);
        int     idx  = n * mdim + m;
        logic [31:0] w = memory.mem[mem_word(O_BASE) + (idx >> 1)];
        int     got  = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL n=%0d m=%0d: got %0d expected %0d (acc=%0d)", n, m, got, e, acc);
          mismatches++;
        end
      end
    end
    if (mismatches) begin
      $display("  %0d/%0d outputs wrong", mismatches, ndim * mdim);
      errors += mismatches;
    end else begin
      $display("  ok, %0d outputs", ndim * mdim);
    end

    // rq_amax holds the last job's largest |out|; check it when the whole
    // matrix was one job.
    if (ndim <= int'(NROWS) && mdim <= 1024) begin
      logic [31:0] got;
      int emax = 0;
      for (int i = 0; i < ndim * mdim; i++) begin
        logic [31:0] w = memory.mem[mem_word(O_BASE) + (i >> 1)];
        int v = i[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
        if (v < 0) v = -v;
        if (v > emax) emax = v;
      end
      bus.get_word(R_RQ_AMAX, got);
      checks++;
      if (int'(got) !== emax) begin
        $display("  FAIL rq_amax: got %0d expected %0d", got, emax);
        errors++;
      end else
        $display("  rq_amax ok (%0d)", emax);
    end
  endtask

  // LayerNorm job (CTRL.ln): phase A, then phase B. N tokens of C channels
  // at A_BASE (rows astride_w words apart), token parameters at P_BASE,
  // gamma at W_BASE, beta at X_BASE; output rows ostride_w words apart.
  function automatic int ln_sat(input longint v);
    return (v > 8191) ? 8191 : (v < -8191) ? -8191 : int'(v);
  endfunction
  function automatic int ln_rq(input longint x, input longint mult, input int sh, input longint bias);
    longint p;
    int v32;
    p = x * mult;
    if (sh != 0) p = p + (64'sd1 <<< (sh - 1));
    p = p >>> sh;
    v32 = int'(p[31:0]);
    return ln_sat(longint'(v32) + bias);
  endfunction
  task automatic ln_wait(input string what);
    logic [31:0] st;
    int guard = 0;
    forever begin
      bus.get_word(R_STATUS, st);
      if (!(st & 32'h1)) break;
      if (++guard > 400000) begin
        $display("FAIL: LN %s did not finish (status=0x%08x)", what, st);
        errors++;
        return;
      end
    end
    if (st & 32'h4) begin
      $display("FAIL: LN %s: bus error latched", what);
      errors++;
    end
  endtask
  task automatic run_ln(input int ndim, input int cdim, input int astride_w, input int ostride_w);
    int mismatches = 0;
    int zq [][];
    longint mult [], bias [], g [], b [];
    int sh [];
    longint zs = $urandom % (1 << 24);
    longint ymax = 0;
    longint fm = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    longint invm = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    int shift = 29 + ($urandom % 4), rr = $urandom % 3, bsr = 5 + ($urandom % 4);
    int amax = 0;
    logic [31:0] ylo, yhi, am;
    $display("--- LayerNorm N=%0d C=%0d (row strides %0d, %0d words)", ndim, cdim, astride_w, ostride_w);
    zq = new[ndim];
    mult = new[ndim]; bias = new[ndim]; sh = new[ndim];
    g = new[cdim]; b = new[cdim];
    for (int t = 0; t < ndim; t++) begin
      zq[t] = new[cdim];
      mult[t] = 32'h2000_0000 + ($urandom % 32'h5fff_ffff);
      sh[t]   = 31 + ($urandom % 4);
      bias[t] = longint'($signed($urandom % 4001)) - 2000;
      memory.mem[mem_word(P_BASE) + 3 * t]     = mult[t][31:0];
      memory.mem[mem_word(P_BASE) + 3 * t + 1] = sh[t];
      memory.mem[mem_word(P_BASE) + 3 * t + 2] = bias[t][31:0];
      for (int w = 0; w < astride_w; w++)
        memory.mem[mem_word(A_BASE) + t * astride_w + w] =
            {16'($signed($urandom % 16383) - 8191), 16'($signed($urandom % 16383) - 8191)};
    end
    for (int c = 0; c < cdim; c++) begin
      g[c] = longint'($signed($urandom % (1 << 19))) - (1 << 18);
      b[c] = longint'($signed($urandom % (1 << 21))) - (1 << 20);
      memory.mem[mem_word(W_BASE) + c] = g[c][31:0];
      memory.mem[mem_word(X_BASE) + c] = b[c][31:0];
    end
    for (int i = 0; i < ndim * ostride_w; i++)
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    // reference: zq, the channel extremes, the largest |y|
    for (int t = 0; t < ndim; t++)
      for (int c = 0; c < cdim; c++) begin
        logic [31:0] xw = memory.mem[mem_word(A_BASE) + t * astride_w + c / 2];
        longint x = c[0] ? longint'($signed(xw[31:16])) : longint'($signed(xw[15:0]));
        zq[t][c] = ln_rq(x, mult[t], sh[t], bias[t]);
      end
    for (int c = 0; c < cdim; c++) begin
      int lo = zq[0][c], hi = zq[0][c];
      longint gg = g[c] * zs;
      for (int t = 1; t < ndim; t++) begin
        if (zq[t][c] < lo) lo = zq[t][c];
        if (zq[t][c] > hi) hi = zq[t][c];
      end
      for (int k = 0; k < 2; k++) begin
        longint y = ((longint'(k ? hi : lo) * gg) >>> 31) + b[c];
        if (y < 0) y = -y;
        if (y > ymax) ymax = y;
      end
    end
    // phase A
    bus.put_word(R_A_ADDR,   A_BASE);
    bus.put_word(R_A_STRIDE, astride_w * 4);
    bus.put_word(R_K_LEN,    cdim);
    bus.put_word(R_N_ROWS,   ndim);
    bus.put_word(R_M_LEN,    ndim);
    bus.put_word(R_P_ADDR,   P_BASE);
    bus.put_word(R_W_ADDR,   W_BASE);
    bus.put_word(R_X_ADDR,   X_BASE);
    bus.put_word(R_LN_ZS,    zs[31:0]);
    bus.put_word(R_CTRL,     32'h1 | 32'h10_0000);
    ln_wait("phase A");
    bus.get_word(R_LN_YLO, ylo);
    bus.get_word(R_LN_YHI, yhi);
    checks++;
    if ({yhi, ylo} !== ymax[63:0]) begin
      $display("  FAIL: LN_YMAX 0x%016x, expected 0x%016x", {yhi, ylo}, ymax);
      mismatches++;
    end
    // phase B
    bus.put_word(R_C_ADDR,   O_BASE);
    bus.put_word(R_C_STRIDE, ostride_w * 4);
    bus.put_word(R_LN_FM,    fm[31:0]);
    bus.put_word(R_LN_INVM,  invm[31:0]);
    bus.put_word(R_LN_SH,    shift | (rr << 8) | (bsr << 16));
    bus.put_word(R_CTRL,     32'h1 | 32'h30_0000);
    ln_wait("phase B");
    for (int c = 0; c < cdim; c++) begin
      longint gc, bc;
      gc = ((longint'(int'(g[c][31:0] << 12)) * fm) >>> 32) >>> rr;
      bc = (((b[c] * invm) >>> 32) + (64'sd1 <<< (bsr - 1))) >>> bsr;
      gc = longint'(int'(gc[31:0]));
      bc = longint'(int'(bc[31:0]));
      for (int t = 0; t < ndim; t++) begin
        logic [31:0] ow;
        int got, e, ae, zi;
        ow = memory.mem[mem_word(O_BASE) + t * ostride_w + c / 2];
        got = c[0] ? int'($signed(ow[31:16])) : int'($signed(ow[15:0]));
        zi = zq[t][c];                    // via int: xsim widens zq[t][c] wrongly
        e = ln_rq(zi, gc, shift, bc);
        ae = e < 0 ? -e : e;
        if (ae > amax) amax = ae;
        checks++;
        if (got !== e) begin
          if (mismatches < 5)
            $display("  FAIL t=%0d c=%0d: got %0d expected %0d (zq %0d, G %0d, B %0d, g %0d, b %0d, fm %0d, invm %0d, sh %0d rr %0d bsr %0d)",
                     t, c, got, e, zq[t][c], gc, bc, g[c], b[c], fm, invm, shift, rr, bsr);
          mismatches++;
        end
      end
    end
    for (int t = 0; t < ndim; t++)
      for (int w = cdim / 2; w < ostride_w; w++)
        if (memory.mem[mem_word(O_BASE) + t * ostride_w + w] !== 32'hdead_beef) begin
          if (mismatches < 5) $display("  FAIL: gap word t=%0d w=%0d written", t, w);
          mismatches++;
        end
    bus.get_word(R_RQ_AMAX, am);
    if (am !== amax) begin
      $display("  FAIL: RQ_AMAX %0d, expected %0d", am, amax);
      mismatches++;
    end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs, largest |y| %0d", ndim * cdim, ymax);
  endtask

  // Range unit (CTRL.rng) and derived parameters (CTRL.dpar): a GEMM whose
  // first tile loads the table, RNG_VMAX/VMIN against the reference, then
  // its requantisation in chunks of chunk rows with the parameters derived
  // by the block. onchip: the result stays in the result RAM; lut: the
  // requantisation maps through a table loaded by the first chunk.
  function automatic int rng_align(input int m, input int sh, input int e);
    int d = sh - e;
    return (d > 31) ? ((m < 0) ? -1 : 0) : (d < 0) ? 0 : (m >>> d);
  endfunction
  function automatic int rng_mulh(input int a, input int b);
    longint p;
    p = longint'(a) * longint'(b);
    return int'(p >>> 32);
  endfunction
  task automatic rq_wait(input string what);
    logic [31:0] st;
    int guard = 0;
    forever begin
      bus.get_word(R_STATUS, st);
      if (!(st & 32'h1)) break;
      if (++guard > 400000) begin
        $display("FAIL: %s did not finish (status=0x%08x)", what, st);
        errors++;
        return;
      end
    end
    if (st & 32'h4) begin
      $display("FAIL: %s: bus error latched", what);
      errors++;
    end
  endtask
  task automatic run_rng(input int ndim, input int kdim, input int mdim, input int bias,
                         input int onchip, input int lut, input int chunk);
    int mismatches = 0;
    int S [2048], B [2048];
    int es = 1 << 30, eb = 1 << 30;
    int beta_m = 32'h4000_0000 + ($urandom % 32'h3fff_ffff), beta_sh = $urandom % 8;
    int fk = 32'h4000_0000 + ($urandom % 32'h3fff_ffff), gb = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    int shift = 40 + ($urandom % 5), r = $urandom % 3, k = 5 + ($urandom % 16);
    longint vmax = 0, vmin = 0;
    logic [31:0] xlo, xhi, nlo, nhi;
    $display("--- RANGE N=%0d K=%0d M=%0d%s%s%s, chunks of %0d", ndim, kdim, mdim,
             bias ? ", bias" : "", onchip ? ", on chip" : "", lut ? ", table" : "", chunk);
    for (int n = 0; n < ndim; n++)
      for (int kk = 0; kk < kdim; kk++)
        poke_a(n, kk, kdim, 16'($signed($urandom % 16383) - 8191));
    for (int m = 0; m < mdim; m++)
      for (int kk = 0; kk < kdim; kk++)
        poke_w(m, kk, kdim, 8'($signed($urandom % 255) - 127));
    // the table: scales {m, sh}, biases (some zero)
    for (int m = 0; m < mdim; m++) begin
      int sm = 32'h4000_0000 + ($urandom % 32'h3fff_ffff), ssh = 40 + ($urandom % 20);
      int bm = (32'h4000_0000 + ($urandom % 32'h3fff_ffff)) * ((m & 1) ? -1 : 1);
      int bsh = 30 + ($urandom % 40);
      if (m % 7 == 3) begin bm = 0; bsh = 0; end
      memory.mem[mem_word(RS_BASE) + 2 * m]     = sm;
      memory.mem[mem_word(RS_BASE) + 2 * m + 1] = ssh;
      memory.mem[mem_word(RB_BASE) + 2 * m]     = bm;
      memory.mem[mem_word(RB_BASE) + 2 * m + 1] = bsh;
      if (ssh < es) es = ssh;
      if (bm != 0 && bsh < eb) eb = bsh;
    end
    if (!bias) eb = 0;
    for (int m = 0; m < mdim; m++) begin
      S[m] = rng_align(int'(memory.mem[mem_word(RS_BASE) + 2 * m]), int'(memory.mem[mem_word(RS_BASE) + 2 * m + 1]), es);
      B[m] = bias ? rng_align(int'(memory.mem[mem_word(RB_BASE) + 2 * m]), int'(memory.mem[mem_word(RB_BASE) + 2 * m + 1]), eb) : 0;
    end
    // the GEMM, tile by tile; the first loads the table
    bus.put_word(R_RNG_S,   RS_BASE);
    bus.put_word(R_RNG_B,   bias ? RB_BASE : 32'h0);
    bus.put_word(R_RNG_E,   (eb << 16) | (es & 32'hffff));
    bus.put_word(R_RNG_BM,  beta_m);
    bus.put_word(R_RNG_BSH, beta_sh);
    for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
      int nt = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
      ctrl_extra = 32'h40_0000 | (n0 == 0 ? 32'h80_0000 : 32'h0) | (onchip ? 32'h400 : 32'h0);
      run_job(A_BASE + 32'(n0 * kdim * 2), W_BASE,
              onchip ? 32'(n0) : C_BASE + 32'(n0 * 4),
              onchip ? ndim : ndim * 4, kdim, mdim, nt, 0, 0);
    end
    ctrl_extra = 32'h0;
    // the reference: accumulators, the range over rows and tiles
    begin
      int acc [];
      acc = new[mdim * ndim];
      for (int m = 0; m < mdim; m++)
        for (int n = 0; n < ndim; n++) begin
          int v = 0;
          for (int kk = 0; kk < kdim; kk++)
            v += int'(peek_a(n, kk, kdim)) * int'(peek_w(m, kk, kdim));
          acc[m * ndim + n] = v;
        end
      for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
        int nt = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
        for (int m = 0; m < mdim; m++) begin
          int mx = acc[m * ndim + n0], mn = acc[m * ndim + n0], bv;
          longint hv, lv;
          for (int n = n0; n < n0 + nt; n++) begin
            if (acc[m * ndim + n] > mx) mx = acc[m * ndim + n];
            if (acc[m * ndim + n] < mn) mn = acc[m * ndim + n];
          end
          bv = rng_mulh(B[m], beta_m) >>> beta_sh;
          hv = longint'(rng_mulh(mx, S[m])) + longint'(bv);
          lv = longint'(rng_mulh(mn, S[m])) + longint'(bv);
          if (hv > vmax) vmax = hv;
          if (lv < vmin) vmin = lv;
        end
      end
      bus.get_word(R_RNG_XLO, xlo); bus.get_word(R_RNG_XHI, xhi);
      bus.get_word(R_RNG_NLO, nlo); bus.get_word(R_RNG_NHI, nhi);
      checks += 2;
      if ({xhi, xlo} !== vmax[63:0] || {nhi, nlo} !== vmin[63:0]) begin
        $display("  FAIL: RNG_VMAX %0d VMIN %0d, expected %0d, %0d", $signed({xhi, xlo}),
                 $signed({nhi, nlo}), vmax, vmin);
        mismatches++;
      end
      // the table for the requantisation
      if (lut)
        for (int i = 0; i < 8192; i++) begin
          int e0 = ((2 * i) - 8192) * 3 / 4, e1 = ((2 * i + 1) - 8192) * 3 / 4;
          memory.mem[mem_word(L_BASE) + i] = {16'(e1), 16'(e0)};
        end
      for (int i = 0; i < ndim * mdim / 2; i++)
        memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
      // the requantisation, parameters from the table
      bus.put_word(R_DP_FK, fk);
      bus.put_word(R_DP_GB, gb);
      bus.put_word(R_DP_SH, shift | (r << 8) | (k << 16) | (bias ? 0 : (1 << 24)));
      bus.put_word(R_LUT_ADDR, L_BASE);
      for (int m0 = 0; m0 < mdim; m0 += chunk) begin
        int mc = (mdim - m0 > chunk) ? chunk : mdim - m0;
        for (int n0 = 0; n0 < ndim; n0 += NROWS) begin
          int nc = (ndim - n0 > int'(NROWS)) ? NROWS : ndim - n0;
          bus.put_word(R_A_ADDR,   onchip ? 32'(m0 * ndim + n0) : C_BASE + 32'((m0 * ndim + n0) * 4));
          bus.put_word(R_A_STRIDE, onchip ? ndim : ndim * 4);
          bus.put_word(R_P_ADDR,   32'h0);
          bus.put_word(R_C_ADDR,   O_BASE + 32'(n0 * mdim * 2 + m0 * 2));
          bus.put_word(R_C_STRIDE, mdim * 2);
          bus.put_word(R_M_LEN,    mc);
          bus.put_word(R_N_ROWS,   nc);
          bus.put_word(R_DP_M0,    m0);
          bus.put_word(R_CTRL,     32'h3 | 32'h100_0000 | (onchip ? 32'h400 : 32'h0)
                                   | (lut ? (32'h20 | ((m0 == 0 && n0 == 0) ? 32'h40 : 32'h0)) : 32'h0));
          rq_wait("dpar requant");
        end
      end
      for (int m = 0; m < mdim; m++) begin
        int mult, bb;
        mult = rng_mulh(S[m], fk) >>> r;
        if (bias) begin
          longint t;
          t = longint'(rng_mulh(B[m], gb)) + (64'sd1 <<< (k - 1));
          bb = int'(t >>> k);
        end else bb = 0;
        for (int n = 0; n < ndim; n++) begin
          int e, got, idx;
          logic [31:0] w;
          e = ln_rq(acc[m * ndim + n], mult, shift, bb);
          if (lut) e = (e * 3) / 4;
          idx = n * mdim + m;
          w = memory.mem[mem_word(O_BASE) + (idx >> 1)];
          got = idx[0] ? int'($signed(w[31:16])) : int'($signed(w[15:0]));
          checks++;
          if (got !== e) begin
            if (mismatches < 5)
              $display("  FAIL n=%0d m=%0d: got %0d expected %0d (acc %0d mult %0d bias %0d)",
                       n, m, got, e, acc[m * ndim + n], mult, bb);
            mismatches++;
          end
        end
      end
    end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, range %0d .. %0d, %0d outputs", vmin, vmax, ndim * mdim);
  endtask

  // The softmax's normalisation: an int16-input requantisation of P^T
  // (rows m = keys, columns n = queries) with one parameter row per n
  // (CTRL.nparam) and, with sat16, saturation at +-32767; and before it the
  // column sums of a job's output (CTRL.msums) to S_ADDR.
  task automatic run_nparam(input int ndim, input int mdim, input int sat16, input int msums);
    int mismatches = 0;
    int mult [128], sh [128], bias [128];
    int lim = sat16 ? 32767 : 8191;
    $display("--- REQUANT A16 NPARAM N=%0d M=%0d%s%s", ndim, mdim, sat16 ? ", sat16" : "",
             msums ? ", column sums" : "");
    // input rows m of N int16 (P^T: values 0 .. 32767), A_STRIDE apart
    for (int m = 0; m < mdim; m++)
      for (int w = 0; w < ndim / 2; w++)
        memory.mem[mem_word(A_BASE) + m * (ndim / 2 + 1) + w] = {16'($urandom % 32768), 16'($urandom % 32768)};
    for (int n = 0; n < ndim; n++) begin
      mult[n] = sat16 ? 32'd32768 + ($urandom % 32767) : 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
      sh[n]   = sat16 ? 16 : 30 + ($urandom % 4);
      bias[n] = sat16 ? 0 : 32'($signed($urandom % 2001) - 1000);
      memory.mem[mem_word(P_BASE) + 3 * n]     = mult[n];
      memory.mem[mem_word(P_BASE) + 3 * n + 1] = sh[n];
      memory.mem[mem_word(P_BASE) + 3 * n + 2] = bias[n];
    end
    for (int i = 0; i < ndim * (mdim + 2) / 2; i++)
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    for (int i = 0; i < mdim + 2; i++)
      memory.mem[mem_word(S_BASE) + i] = 32'hdead_beef;
    bus.put_word(R_A_ADDR,   A_BASE);
    bus.put_word(R_A_STRIDE, (ndim / 2 + 1) * 4);
    bus.put_word(R_P_ADDR,   P_BASE);
    bus.put_word(R_S_ADDR,   msums ? S_BASE : 32'h0);
    bus.put_word(R_C_ADDR,   O_BASE);
    bus.put_word(R_C_STRIDE, (mdim + 2) * 2);                 // two gap columns per row
    bus.put_word(R_M_LEN,    mdim);
    bus.put_word(R_N_ROWS,   ndim);
    bus.put_word(R_CTRL,     32'h3 | 32'h80 | 32'h400_0000 | (sat16 ? 32'h800_0000 : 32'h0)
                             | (msums ? 32'h200_0000 : 32'h0));
    rq_wait("nparam requant");
    for (int m = 0; m < mdim; m++) begin
      int sum = 0;
      for (int n = 0; n < ndim; n++) begin
        logic [31:0] iw, ow;
        int x, e, got, idx;
        longint r;
        iw = memory.mem[mem_word(A_BASE) + m * (ndim / 2 + 1) + n / 2];
        x = n[0] ? int'($signed(iw[31:16])) : int'($signed(iw[15:0]));
        r = longint'(x) * longint'(mult[n]);
        r = (r + (64'sd1 <<< (sh[n] - 1))) >>> sh[n];
        e = int'(r[31:0]) + bias[n];
        e = (e > lim) ? lim : (e < -lim) ? -lim : e;
        sum += e;
        idx = n * (mdim + 2) + m;
        ow = memory.mem[mem_word(O_BASE) + (idx >> 1)];
        got = idx[0] ? int'($signed(ow[31:16])) : int'($signed(ow[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5) $display("  FAIL n=%0d m=%0d: got %0d expected %0d", n, m, got, e);
          mismatches++;
        end
      end
      if (msums) begin
        checks++;
        if (int'(memory.mem[mem_word(S_BASE) + m]) !== sum) begin
          if (mismatches < 5) $display("  FAIL sum m=%0d: got %0d expected %0d", m,
                                       int'(memory.mem[mem_word(S_BASE) + m]), sum);
          mismatches++;
        end
      end
    end
    for (int n = 0; n < ndim; n++) begin
      logic [31:0] ow = memory.mem[mem_word(O_BASE) + (n * (mdim + 2) + mdim) / 2];
      if (ow !== 32'hdead_beef) begin
        if (mismatches < 5) $display("  FAIL: gap of row %0d written", n);
        mismatches++;
      end
    end
    if (msums && memory.mem[mem_word(S_BASE) + mdim] !== 32'hdead_beef) begin
      $display("  FAIL: a sum past M_LEN written");
      mismatches++;
    end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", ndim * mdim);
  endtask

  // Horizontal interpolation (CTRL.hlerp): w source pixels of C channels
  // (pixels astride_w words apart) to ow output pixels (ostride_w words
  // apart), align_corners, weights in Q8 as the driver computes them.
  // CTRL.pmax for the next run_hlerp / run_vadd: the maximum instead
  bit pmax_tb = 1'b0;

  task automatic run_hlerp(input int w, input int cdim, input int ow, input int astride_w,
                           input int ostride_w);
    int mismatches = 0;
    int x0 [1024], x1 [1024], wq [1024];
    $display("--- HLERP w=%0d C=%0d -> %0d%s", w, cdim, ow, pmax_tb ? ", max" : "");
    for (int p = 0; p < w; p++)
      for (int i = 0; i < astride_w; i++)
        memory.mem[mem_word(A_BASE) + p * astride_w + i] =
            {16'($signed($urandom % 16383) - 8191), 16'($signed($urandom % 16383) - 8191)};
    for (int j = 0; j < ow; j++) begin
      int num, den, j0, q;
      j0 = 0; q = 0;
      if (ow > 1) begin
        num = j * (w - 1); den = ow - 1;
        j0 = num / den;
        q = ((num % den) * 512 + den) / (2 * den);
      end
      if (j0 > w - 1) j0 = w - 1;
      x0[j] = j0; x1[j] = (j0 + 1 < w) ? j0 + 1 : w - 1; wq[j] = q;
      memory.mem[mem_word(P_BASE) + 3 * j]     = x0[j] | (x1[j] << 16);
      memory.mem[mem_word(P_BASE) + 3 * j + 1] = 0;
      memory.mem[mem_word(P_BASE) + 3 * j + 2] = wq[j];
    end
    for (int i = 0; i < ow * ostride_w; i++)
      memory.mem[mem_word(O_BASE) + i] = 32'hdead_beef;
    bus.put_word(R_A_ADDR,   A_BASE);
    bus.put_word(R_A_STRIDE, astride_w * 4);
    bus.put_word(R_P_ADDR,   P_BASE);
    bus.put_word(R_C_ADDR,   O_BASE);
    bus.put_word(R_C_STRIDE, ostride_w * 4);
    bus.put_word(R_K_LEN,    cdim);
    bus.put_word(R_M_LEN,    ow);
    bus.put_word(R_N_ROWS,   w);
    bus.put_word(R_S_ADDR,   32'h0);
    bus.put_word(R_CTRL,     32'h3 | 32'h1000_0000 | (pmax_tb ? 32'h8000_0000 : 32'h0));
    rq_wait("hlerp");
    for (int j = 0; j < ow; j++)
      for (int c = 0; c < cdim; c++) begin
        logic [31:0] aw, bw, ow_;
        int a, b, e, got;
        aw = memory.mem[mem_word(A_BASE) + x0[j] * astride_w + c / 2];
        bw = memory.mem[mem_word(A_BASE) + x1[j] * astride_w + c / 2];
        a = c[0] ? int'($signed(aw[31:16])) : int'($signed(aw[15:0]));
        b = c[0] ? int'($signed(bw[31:16])) : int'($signed(bw[15:0]));
        e = pmax_tb ? ((a > b) ? a : b) : (a * (256 - wq[j]) + b * wq[j]) >>> 8;
        ow_ = memory.mem[mem_word(O_BASE) + j * ostride_w + c / 2];
        got = c[0] ? int'($signed(ow_[31:16])) : int'($signed(ow_[15:0]));
        checks++;
        if (got !== e) begin
          if (mismatches < 5) $display("  FAIL j=%0d c=%0d: got %0d expected %0d", j, c, got, e);
          mismatches++;
        end
      end
    for (int j = 0; j < ow; j++)
      for (int i = cdim / 2; i < ostride_w; i++)
        if (memory.mem[mem_word(O_BASE) + j * ostride_w + i] !== 32'hdead_beef) begin
          if (mismatches < 5) $display("  FAIL: gap of pixel %0d written", j);
          mismatches++;
        end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", ow * cdim);
  endtask

  // Vector add (CTRL.lerp | CTRL.vadd): rows a and b of K int16,
  // stride_words apart; word j = per lane sat14(round(a mx / 2^sx) +
  // round(b mh / 2^sh)); RQ_AMAX the largest |out|.
  task automatic run_vadd(input int kdim, input int stride_words, input int sx, input int shh);
    int mismatches = 0, amax = 0;
    longint mx = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    longint mh = 32'h4000_0000 + ($urandom % 32'h3fff_ffff);
    logic [31:0] am;
    $display("--- VADD K=%0d stride=%0d words, shifts %0d, %0d%s", kdim, stride_words, sx, shh,
             pmax_tb ? ", max" : "");
    for (int i = 0; i < kdim / 2 + stride_words; i++)
      memory.mem[mem_word(A_BASE) + i] = {16'($signed($urandom % 16383) - 8191),
                                          16'($signed($urandom % 16383) - 8191)};
    for (int i = 0; i < kdim / 2 + 4; i++)
      memory.mem[mem_word(C_BASE) + i] = 32'hdead_beef;
    bus.put_word(R_A_ADDR,   A_BASE);
    bus.put_word(R_A_STRIDE, stride_words * 4);
    bus.put_word(R_W_ADDR,   A_BASE);
    bus.put_word(R_W_STRIDE, 0);
    bus.put_word(R_C_ADDR,   C_BASE);
    bus.put_word(R_C_STRIDE, 0);
    bus.put_word(R_S_ADDR,   0);
    bus.put_word(R_K_LEN,    kdim);
    bus.put_word(R_M_LEN,    1);
    bus.put_word(R_N_ROWS,   2);
    bus.put_word(R_ADD_MX,   mx[31:0]);
    bus.put_word(R_ADD_MH,   mh[31:0]);
    bus.put_word(R_ADD_SH,   sx | (shh << 8));
    bus.put_word(R_CTRL,     32'h1 | 32'h8_0000 | 32'h2000_0000 | (pmax_tb ? 32'h8000_0000 : 32'h0));
    rq_wait("vadd");
    for (int j = 0; j < kdim / 2; j++) begin
      logic [31:0] aw, bw, ow;
      aw = memory.mem[mem_word(A_BASE) + j];
      bw = memory.mem[mem_word(A_BASE) + j + stride_words];
      ow = memory.mem[mem_word(C_BASE) + j];
      for (int l = 0; l < 2; l++) begin
        int a, b, got, e, ra, rb;
        longint p;
        a = l ? int'($signed(aw[31:16])) : int'($signed(aw[15:0]));
        b = l ? int'($signed(bw[31:16])) : int'($signed(bw[15:0]));
        got = l ? int'($signed(ow[31:16])) : int'($signed(ow[15:0]));
        p = longint'(a) * mx; if (sx) p = p + (64'sd1 <<< (sx - 1)); p = p >>> sx; ra = int'(p[31:0]);
        p = longint'(b) * mh; if (shh) p = p + (64'sd1 <<< (shh - 1)); p = p >>> shh; rb = int'(p[31:0]);
        e = pmax_tb ? ln_sat((ra > rb) ? longint'(ra) : longint'(rb))
                    : ln_sat(longint'(ra) + longint'(rb));
        if ((e < 0 ? -e : e) > amax) amax = e < 0 ? -e : e;
        checks++;
        if (got !== e) begin
          if (mismatches < 5) $display("  FAIL word %0d lane %0d: got %0d expected %0d", j, l, got, e);
          mismatches++;
        end
      end
    end
    if (memory.mem[mem_word(C_BASE) + kdim / 2] !== 32'hdead_beef) begin
      $display("  FAIL: a word past the end was written");
      mismatches++;
    end
    bus.get_word(R_RQ_AMAX, am);
    if (am !== amax) begin
      $display("  FAIL: RQ_AMAX %0d, expected %0d", am, amax);
      mismatches++;
    end
    if (mismatches) begin
      $display("  %0d wrong", mismatches);
      errors += mismatches;
    end else
      $display("  ok, %0d outputs", kdim);
  endtask

  // ------------------------------------------------------------------ main

  initial begin
    logic [31:0] caps;

    errors = 0;
    checks = 0;
    x_errors = 0;

    bus.reset();

    bus.get_word(R_CAPS, caps);
    $display("caps = 0x%08x (nrows=%0d kmax=%0d)", caps, caps[7:0], caps[19:8]);
    if (caps[7:0] !== NROWS[7:0] || caps[19:8] !== KMAX[11:0] || caps[23:20] !== 4'b1111) begin
      $display("FAIL: caps does not match the parameters");
      errors++;
    end

    if ($test$plusargs("va_only")) begin
      run_vadd(64, 40, 31, 30);
      run_vadd(2048, 1100, 0, 31);
      $display("student_gemm_tb VADD-only: %0d errors", errors);
      $finish;
    end
    if ($test$plusargs("hl_only")) begin
      run_hlerp(72, 32, 126, 16, 16);
      run_hlerp(9, 64, 18, 33, 34);
      $display("student_gemm_tb HLERP-only: %0d errors", errors);
      $finish;
    end
    if ($test$plusargs("smx_only")) begin
      run_nparam(82, 82, 1, 0);
      run_nparam(82, 82, 1, 1);
      run_nparam(20, 30, 0, 1);
      $display("student_gemm_tb SMX-only: %0d errors", errors);
      $finish;
    end
    if ($test$plusargs("rng_only")) begin
      run_rng(20, 64, 30, 1, 0, 0, 16);
      run_rng(130, 32, 40, 0, 0, 1, 20);
      run_rng(82, 64, 60, 1, 1, 0, 32);
      $display("student_gemm_tb RNG-only: %0d errors", errors);
      $finish;
    end
    if ($test$plusargs("ln_only")) begin
      run_ln(3, 6, 4, 5);
      run_ln(82, 384, 200, 196);
      $display("student_gemm_tb LN-only: %0d errors", errors);
      $finish;
    end
    run_gemm(4,  8,   3);    // smaller than one tile
    // Partial FIRST tile with a weight stream long enough that reads are
    // still being issued after the first drain. This is the shape the
    // software self-test uses, and the one that exposed a stale t_q
    // indexing an accumulator whose A-tile row was never loaded.
    run_gemm(8,  32,  16);
    run_gemm(16, 64,  8);    // exactly one tile
    run_gemm(20, 64,  6);    // two tiles, second one partial
    run_gemm(17, 128, 4);    // partial tile of a single row
    run_gemm(16, 384, 12);   // a shape the model actually uses
    run_gemm(16, 384, 64);   // enough weight rows that the MAC array dominates

    // Patch embedding, the exact shape the model issues. On hardware this is
    // the only GEMM that disagrees with the CPU kernel, and it does so
    // deterministically: one accumulator word of 31104 is never written
    // (m=233, n=31). K=588 is unique to this shape, and N=81 leaves a final
    // tile of a single row.
    run_gemm(81, 588, 384);

    // NROWS = 64 shapes: one exact tile, and the encoder's 82 tokens as a
    // full tile plus a partial one of 18.
    run_gemm(64, 128, 8);
    run_gemm(82, 384, 12);
    run_gemm(130, 64, 8);    // NROWS = 128: a full tile plus 2
    run_gemm(128, 32, 4);    //                 exactly one tile

    // Strided rows. First a reduction split in two halves (rows 192 wide,
    // columns 96..191); then the attention shape: a 64-wide head out of
    // 576-wide rows, unaligned to the tile.
    run_gemm(70, 96, 8,  192, 96);
    run_gemm(66, 64, 20, 576, 64);
    run_gemm(66, 64, 20, 576, 0);

    // Statistics stream on, then requantise what the GEMM left behind.
    stats_addr = S_BASE;
    run_gemm(82, 128, 12);   run_requant(82, 12);     // two tiles
    run_gemm(20, 64, 30);    run_requant(20, 30);     // one partial tile
    run_requant(20, 30, 46);                          // small outputs: rq_amax < 8191
    // epilogue: ReLU alone, add, add + ReLU; one chunk and chunks of 512
    run_gemm(20, 64, 30);    run_requant_epi(20, 30, 0);
    run_requant_epi(20, 30, 1);
    run_requant_epi(20, 30, 2);
    run_gemm(70, 96, 1100);  run_requant_epi(70, 1100, 1);  // 512 + 512 + 76 rows
    run_gemm(130, 64, 8);    run_requant_epi(130, 8, 2);    // two n-tiles
    run_gemm(70, 96, 1100);  run_requant(70, 1100);   // M over one param chunk
    // lookup table (GELU): plain, with ReLU, with add; several chunks
    run_gemm(82, 96, 600);   run_requant_lut(82, 600, 0, 0);   // 3 chunks, table reused
    run_requant_lut(82, 600, 0, 1);
    run_gemm(20, 64, 30);    run_requant_lut(20, 30, 1, 0);
    run_gemm(130, 64, 8);    run_requant_lut(130, 8, 1, 1);    // two n-tiles
    // int16 weights: attention's shapes (K = 64 scores, K = 84 context),
    // two tiles, strided rows, with statistics on; then an int8 GEMM again
    run_gemm_w16(82, 64, 82, 0);
    run_gemm_w16(82, 84, 64, 1);
    run_gemm_w16(130, 64, 8, 0);
    // weights shifted as they enter the MACs (CTRL.wsh)
    run_gemm_w16(82, 64, 82, 1, 2);
    run_gemm_w16(20, 64, 30, 0, 5);
    run_gemm_w16(20, 64, 30, 0, 0);            // and without again
    // LERP jobs (CTRL.lerp), then a plain GEMM again
    run_lerp(2016, 2016, 147);                 // the head's row chunk, rows adjacent
    run_lerp(64, 40, 0);
    run_lerp(64, 40, 255);
    run_lerp(8, 4, 128);                       // short rows, adjacent (A_STRIDE 0 would mean packed)
    run_lerp(2048, 1100, 1);                   // KMAX
    run_gemm(20, 64, 30);
    // the interpolating lookup table (CTRL.lutint), then the direct one again
    run_gemm(82, 64, 30);   run_requant_lutint(82, 30, 0);
    run_gemm(130, 64, 8);   run_requant_lutint(130, 8, 1);
    run_gemm(20, 64, 30);   run_requant_epi(20, 30, 0);
    run_gemm(20, 64, 30);
    // int16 input: LayerNorm's two shapes (tokens as rows, channels as
    // rows), n-tiles, negative multipliers, and with the table
    run_requant_a16(384, 82, 0);                     // 3 n-tiles of 128
    run_requant_a16(82, 384, 0);                     // 2 m-chunks
    run_requant_a16(20, 30, 1);
    // output row statistics: LayerNorm's first job (3 tiles of 128 rows),
    // with ReLU, with the table; then a plain job
    run_requant_ostats(384, 82, 0, 0);
    run_requant_ostats(82, 30, 1, 0);
    run_requant_ostats(20, 30, 0, 1);
    // ... with the row sums (CTRL.osums): LayerNorm's input statistics
    run_requant_ostats(82, 256, 0, 0, 1);
    run_requant_ostats(82, 128, 1, 0, 1);
    run_requant_ostats(384, 82, 0, 0, 1);      // three tiles
    run_requant_ostats(20, 30, 0, 1, 1);
    run_requant_ostats(2, 30, 0, 0, 1);        // two rows (A16 needs an even count)
    run_requant_ostats(4, 2, 0, 0, 1);         // tiny rows: statistics right after the output
    run_requant_ostats(20, 30, 0, 0, 0);       // and without again
    // results kept on chip: encoder shapes (82 rows), several chunks
    run_onchip(82, 64, 600);
    run_onchip(20, 128, 30);
    // and a plain job afterwards must not use the table
    run_gemm(20, 64, 30);    run_requant_epi(20, 30, 1);
    stats_addr = 0;

    // LayerNorm jobs (CTRL.ln): the encoder's shape, a full tile, tiny
    // and odd shapes, KMAX; then the other jobs again
    run_ln(82, 384, 192, 192);
    run_ln(82, 384, 200, 196);
    run_ln(1, 2, 1, 2);
    run_ln(3, 6, 4, 5);
    run_ln(128, 512, 256, 256);
    run_ln(4, 2048, 1024, 1024);
    run_gemm(20, 64, 30);    stats_addr = S_BASE;
    run_gemm(20, 64, 30);    run_requant_epi(20, 30, 1);
    run_requant_a16(82, 384, 0);
    // the range unit and derived parameters (CTRL.rng, CTRL.dpar), with and
    // without statistics, then the plain jobs again
    run_rng(82, 64, 60, 1, 0, 0, 32);
    run_rng(20, 64, 30, 1, 1, 0, 16);            // on chip
    stats_addr = 0;
    run_rng(130, 32, 40, 0, 0, 1, 20);           // two tiles, no bias, table
    run_rng(3, 8, 2048, 1, 0, 0, 1024);          // the whole table
    run_rng(82, 64, 60, 1, 1, 1, 60);            // on chip with the table
    stats_addr = S_BASE;
    run_gemm(20, 64, 30);    run_requant(20, 30);
    stats_addr = 0;
    // the softmax's normalisation: parameters per output row, 15-bit
    // saturation, column sums; then the plain jobs again
    run_nparam(82, 82, 1, 0);                    // the attention's shape
    run_nparam(82, 82, 1, 1);
    run_nparam(20, 30, 0, 1);                    // 14-bit, with bias, column sums
    run_nparam(128, 1024, 1, 1);                 // full tile, M = KWORDS
    run_nparam(2, 2, 1, 1);
    // horizontal interpolation (CTRL.hlerp): the DPT head's shapes, gaps,
    // one pixel, a full tile, KMAX channels
    run_hlerp(72, 32, 126, 16, 16);
    run_hlerp(9, 64, 18, 33, 34);
    run_hlerp(36, 64, 72, 32, 32);
    run_hlerp(1, 4, 3, 2, 3);
    run_hlerp(128, 16, 1000, 8, 8);
    run_hlerp(2, 2048, 4, 1024, 1024);
    // vector add (CTRL.vadd): the fusion's row chunks, shifts about 31 (as
    // the add's factors near 1), no shift, KMAX; then a LERP job again
    run_vadd(64, 40, 31, 30);
    run_vadd(2016, 2016, 32, 31);
    run_vadd(4, 2, 0, 1);
    run_vadd(2048, 1100, 31, 33);
    run_lerp(64, 40, 147);
    stats_addr = S_BASE;
    run_gemm(20, 64, 30);    run_requant(20, 30);
    run_requant_ostats(82, 30, 1, 0, 1);
    stats_addr = 0;

    // Convolutions through gather mode.
    run_conv(9, 9, 64, 3, 1, 1, 12, 9);        // 3x3 pad 1: N=81, K=576
    run_conv(9, 9, 32, 3, 2, 1, 8, 9);         // stride 2: N=25
    run_conv(9, 9, 384, 3, 2, 1, 6, 5);        // K=3456 split 5+4 positions
    run_conv(10, 7, 16, 3, 1, 1, 4, 9);        // non-square, N=70
    run_conv(12, 12, 16, 3, 1, 1, 4, 9);       // N=144: a full 128-row tile + 16
    // The same with tap reuse (CTRL.greuse): the block must ignore it for
    // stride 2 and for split kernels, and give the same result otherwise.
    ctrl_extra = 32'h800;
    run_conv(9, 9, 64, 3, 1, 1, 12, 9);
    run_conv(9, 9, 32, 3, 2, 1, 8, 9);         // stride 2: no reuse
    run_conv(9, 9, 384, 3, 2, 1, 6, 5);        // split: no reuse
    run_conv(10, 7, 16, 3, 1, 1, 4, 9);
    run_conv(12, 12, 16, 3, 1, 1, 4, 9);       // tiles start inside a row
    run_conv(20, 20, 32, 3, 1, 1, 8, 9);       // N=400, four tiles
    run_conv(11, 13, 8, 5, 1, 2, 4, 25);       // k=5, pad 2
    run_conv(8, 9, 12, 2, 1, 0, 4, 4);         // k=2, no padding
    run_conv(9, 9, 16, 1, 1, 0, 4, 1);         // k=1: nothing to reuse
    // ReLU on the gathered image (CTRL.grelu), with and without reuse
    ctrl_extra = 32'h2800;
    run_conv(20, 20, 32, 3, 1, 1, 8, 9);
    run_conv(12, 12, 16, 3, 1, 1, 4, 9);
    ctrl_extra = 32'h2000;
    run_conv(9, 9, 384, 3, 2, 1, 6, 5);        // split kernel, stride 2
    run_conv(9, 9, 64, 3, 1, 1, 12, 9);
    ctrl_extra = 32'h0;
    run_conv(20, 20, 32, 3, 1, 1, 8, 9);       // the same shape without reuse, for the cycles
    // Upper limit after the ReLU (RQ_CLAMP, ReLU6): with and without add,
    // then off again
    clamp_tb = 500;
    run_gemm(20, 64, 30);    run_requant_epi(20, 30, 0);
    run_gemm(20, 64, 30);    run_requant_epi(20, 30, 2);
    clamp_tb = -1;
    run_gemm(20, 64, 30);    run_requant_epi(20, 30, 0);
    // Maximum (CTRL.pmax): vadd and hlerp, as max pooling uses them
    pmax_tb = 1'b1;
    run_vadd(64, 40, 31, 30);
    run_vadd(2048, 1100, 0, 0);
    run_hlerp(72, 32, 126, 16, 16);
    run_hlerp(128, 16, 64, 8, 8);
    run_hlerp(2, 2048, 4, 1024, 1024);
    pmax_tb = 1'b0;
    run_vadd(64, 40, 31, 30);                  // and back to the sum
    // Depthwise convolutions (CTRL.dw)
    run_dwconv(9, 9, 16, 3, 1, 1);             // N=81, one tile
    run_dwconv(12, 12, 32, 3, 1, 1);           // N=144: two tiles
    run_dwconv(10, 7, 64, 3, 2, 1);            // stride 2, non-square
    run_dwconv(11, 13, 8, 5, 1, 2);            // k=5: 25 taps, padded to 26
    run_dwconv(8, 8, 6, 2, 1, 0);              // k=2: 4 taps, no pad tap; odd C/2
    ctrl_extra = 32'h2000;
    run_dwconv(12, 12, 32, 3, 1, 1);           // with ReLU on the image
    ctrl_extra = 32'h0;
    // a channel range of a wider image (G_PITCH)
    pitch_tb = 40;
    run_dwconv(9, 9, 16, 3, 1, 1);
    run_dwconv(10, 7, 32, 3, 2, 1);
    pitch_tb = 0;
    run_dwconv(9, 9, 16, 3, 1, 1);             // and back to C
    // depthwise with tap reuse (CTRL.greuse): stride 1 reuses, stride 2 not
    ctrl_extra = 32'h800;
    run_dwconv(12, 12, 32, 3, 1, 1);
    run_dwconv(11, 13, 8, 5, 1, 2);
    run_dwconv(10, 7, 64, 3, 2, 1);
    pitch_tb = 40;
    run_dwconv(9, 9, 16, 3, 1, 1);             // with G_PITCH
    pitch_tb = 0;
    ctrl_extra = 32'h0;

    if (x_errors) begin
      $display("X on the host A channel in %0d cycles", x_errors);
      errors += x_errors;
    end

    $display("=======================================");
    if (errors == 0)
      $display("student_gemm_tb PASSED (%0d words checked)", checks);
    else
      $display("student_gemm_tb FAILED (%0d errors, %0d words checked)", errors, checks);
    $display("=======================================");
    $finish;
  end

endmodule
