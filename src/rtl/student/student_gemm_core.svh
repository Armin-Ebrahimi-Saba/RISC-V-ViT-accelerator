// Included by student_gemm.sv inside module student_gemm.
// GEMM core: A tile RAM, A load, MAC, drain and the control state machine.
// This file is not a module. It uses the signals of student_gemm.

  // --------------------------------------------------------------- A tile RAM

  logic [AW-1:0]    a_wr_addr, a_rd_addr;  // word address, shared by all NROWS row-RAMs
  logic [31:0]      a_wr_data;             // data written to whichever row a_we selects
  logic [NROWS-1:0] a_we;                  // one write-enable bit per row RAM
  logic [31:0]      a_q [NROWS];           // read output of each row RAM, one cycle after a_rd_addr

  // NROWS independent single-port RAMs, one per activation row of the tile,
  // so all of them can be read together every cycle during the MAC phase.
  for (genvar r = 0; r < int'(NROWS); r++) begin : gen_arow
    (* ram_style = "block" *) logic [31:0] mem [KWORDS];
    always_ff @(posedge clk_i) begin
      if (a_we[r]) mem[a_wr_addr] <= a_wr_data;
      a_q[r] <= mem[a_rd_addr];
    end
  end

  // ------------------------------------------------------------- A load phase

  logic [AW-1:0]  a_ld_word_q;  // word index inside the current row
  logic [NRW-1:0] a_ld_row_q;   // which tile row is currently being filled
  logic [AW-1:0] k_words;       // 32-bit words per activation row

  assign k_words = AW'(k_len_q >> 1);

  // Requantisation: the acc chunk arrives row m by row m (n inner), and goes
  // into RAM row n at word m, so that afterwards RAM row n holds out row n.
  logic [AW-1:0]  rq_m_q;       // load: current acc row m; out: current word
  logic [NRW-1:0] rq_n_q;       // load: current column n;  out: current row
  logic [AW-1:0]  rq_mlen;      // rows m in this chunk (M_LEN)
  assign rq_mlen = AW'(m_len_q);
  // Residual chunk: in add mode an acc chunk is at most KWORDS/2 rows, so the
  // upper half of every tile-RAM row is free for that row's residual words.
  localparam logic [AW-1:0] XOFF = AW'(KWORDS / 2);
  logic [AW-1:0]  rq_xw_q;      // residual load: word within the row
  logic [AW-1:0]  rq_xwords;    // residual words per row = M_LEN/2
  logic           rq_x_done;    // residual chunk fully loaded
  assign rq_xwords = AW'(m_len_q >> 1);
  logic [1:0]     rq_p_sel_q;   // param load: which of the three words is arriving
  logic [AW-1:0]  rq_p_cnt_q;   // param load: row m being filled
  logic           rq_p_done;    // the {mult,shift,bias} table has been fully loaded
  logic           rq_acc_done;  // the acc chunk has been fully loaded, transposed, into tile RAM
  logic           rq_out_done;  // every output word has been streamed out and acknowledged
  logic           rq_adv;       // this cycle, the output pipeline consumes one more element

  // A-tile RAM write side: shared between loading a GEMM's A tile
  // (ST_LOAD_A, rows in order) and loading a requant chunk transposed
  // (RQ_LOAD_ACC, row = n instead of the arrival order m).
  // The word being written into the tile during LOAD_A: a bus beat, or a
  // zero when the gather walker is over an out-of-bounds kernel position.
  logic        ld_valid;
  logic [31:0] ld_data;
  // Gather: a word comes from the bus (through the FIFO gf_*) for an
  // in-bounds position the issuer read, is a zero for an out-of-bounds one,
  // and is a copy from the previous tile row for a reused one (gw_reuse).
  logic        gw_reuse, gw_bus;
  logic        gf_valid, gf_full, gf_push, gf_pop;
  logic [31:0] gf_data;
  assign gw_bus   = gw_inb & ~gw_reuse;
  assign ld_valid = gather_q ? (gw_bus ? gf_valid : 1'b1) : rd_valid;
  logic [31:0] gf_relu;   // the bus word, rectified with CTRL.grelu
  assign gf_relu  = {(grelu_q & gf_data[31]) ? 16'd0 : gf_data[31:16],
                     (grelu_q & gf_data[15]) ? 16'd0 : gf_data[15:0]};
  assign ld_data  = gather_q ? (gw_bus ? gf_relu : 32'd0) : rd_data;

  // Gather read FIFO: the reorder buffer drains into it whenever it has
  // room, so reads for new taps continue while the writer copies.
  localparam int unsigned GFD = 128;
  localparam int unsigned GFA = $clog2(GFD);
  (* ram_style = "distributed" *) logic [31:0] gf_mem [GFD];
  logic [GFA-1:0] gf_wp_q, gf_rp_q;
  logic [GFA:0]   gf_cnt_q;
  assign gf_valid = gf_cnt_q != '0;
  assign gf_full  = gf_cnt_q == (GFA+1)'(GFD);
  assign gf_data  = gf_mem[gf_rp_q];
  assign gf_push  = (state_q == ST_LOAD_A) & gather_q & rd_valid & ~gf_full;
  assign gf_pop   = (state_q == ST_LOAD_A) & gather_q & gw_bus & gf_valid;
  always_ff @(posedge clk_i) begin
    if (gf_push) gf_mem[gf_wp_q] <= rd_data;
  end
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      gf_wp_q <= '0; gf_rp_q <= '0; gf_cnt_q <= '0;
    end else if (state_q == ST_IDLE) begin
      gf_wp_q <= '0; gf_rp_q <= '0; gf_cnt_q <= '0;
    end else begin
      if (gf_push) gf_wp_q <= gf_wp_q + 1'b1;
      if (gf_pop)  gf_rp_q <= gf_rp_q + 1'b1;
      gf_cnt_q <= gf_cnt_q + (gf_push ? 1'b1 : 1'b0) - (gf_pop ? 1'b1 : 1'b0);
    end
  end

  // Gather writes one cycle late (stage g1): a copy reads word
  // a_ld_word_q + C/2 of every row this cycle (a_rd_addr), and row t-1's
  // word is in a_q the next.
  logic           g1_we_q, g1_copy_q;
  logic [RW-1:0]  g1_row_q;
  logic [AW-1:0]  g1_addr_q;
  logic [31:0]    g1_data_q;
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) g1_we_q <= 1'b0;
    else         g1_we_q <= (state_q == ST_LOAD_A) & gather_q & ld_valid;
  end
  always_ff @(posedge clk_i) begin
    g1_copy_q <= gw_reuse;
    g1_row_q  <= a_ld_row_q[RW-1:0];
    g1_addr_q <= a_ld_word_q;
    g1_data_q <= ld_data;
  end
  logic [31:0] g1_prev;                  // row t-1's word, for a copy
  assign g1_prev = a_q[RW'(g1_row_q - 1'b1)];

  logic           ln_v7, ln_p2_7;              // LN pipeline stage 7 (declared early)
  logic [RW-1:0]  ln_t7;
  logic [AW-1:0]  ln_w7, ln_w_q;
  logic signed [31:0] ln_ve7, ln_vo7;
  logic           ln_wb;                       // LN_P1: zq back into the tile
  assign ln_wb = ln_v7 & ~ln_p2_7;
  assign a_wr_data = ln_wb ? {ln_vo7[15:0], ln_ve7[15:0]}
                   : (onchip_q && state_q == RQ_LOAD_ACC) ? cr_rdata2_q
                   : g1_we_q ? (g1_copy_q ? g1_prev : g1_data_q) : ld_data;
  always_comb begin
    a_we      = '0;
    a_wr_addr = g1_we_q ? g1_addr_q : a_ld_word_q;
    if ((state_q == ST_LOAD_A) && ld_valid && !gather_q) a_we[a_ld_row_q[RW-1:0]] = 1'b1;
    if (g1_we_q) a_we[g1_row_q] = 1'b1;
    if (state_q == RQ_LOAD_ACC) begin
      a_wr_addr = rq_m_q;
      if (acc_valid) begin
        a_we[rq_n_q[RW-1:0]] = 1'b1;
        if (a16_q) a_we[RW'(rq_n_q[RW-1:0] + 1'b1)] = 1'b1;  // A16: the pair's 2nd column
      end
    end
    if (state_q == RQ_LOAD_X) begin
      a_wr_addr = XOFF + rq_xw_q;
      if (rd_valid) a_we[rq_n_q[RW-1:0]] = 1'b1;
    end
    if (ln_wb) begin
      a_wr_addr = ln_w7;
      a_we[ln_t7] = 1'b1;
    end
  end

  // ---------------------------------------------------------------- MAC phase

  logic [31:0]    wbuf_q;      // latest 32-bit W beat (4 packed int8 weights)
  logic           wbuf_val_q;  // wbuf_q holds a beat not yet fully consumed
  logic [1:0]     wsel_q;      // which of the 4 bytes in wbuf_q is next
  logic [KCW-1:0] kcnt_q;      // reduction index k, 0..K-1, within the current W row
  logic [15:0]    m_q;         // which W row (0..M-1) is currently being processed

  logic adv, wlast, klast;
  // adv:   this cycle a weight byte is consumed and one MAC happens
  // wlast: wsel_q is on the buffer's last (4th) byte
  // klast: this is the last k of the current W row

  // A weight row may end (its last k issued) only once the previous
  // row's drain is over: the shadow bank dr_q holds one row.
  logic at_klast, rowp_q;   // rowp_q: a row has ended, its drain is not over
  assign at_klast = (kcnt_q == (mac_k_q - KCW'(2)));
  assign adv   = (state_q == ST_MAC) & wbuf_val_q & ~(at_klast & rowp_q);
  assign wlast = (w16_q | (wsel_q == 2'd1));
  assign klast = adv & at_klast;

  // A-tile read address: the requant output stage reads row rq_m_q (one
  // word = one output row m); the MAC phase reads word k/2 of every row.
  // In add mode the output pipeline reads the tile RAM twice per element:
  // the accumulator in the cycle the element enters, the residual word the
  // cycle after (rq_xcyc_q); no element enters on that second cycle.
  logic          rq_xcyc_q;
  logic [AW-1:0] rq_xaddr_q;
  logic [AW:0]   lp_j_q;           // ST_LERP: the output word
  assign a_rd_addr = (state_q == LN_P1 || state_q == LN_P2) ? ln_w_q
                   : (state_q == HL_OUT)   ? hl_c_q
                   : (state_q == VA_OUT)   ? va_c_q
                   : (state_q == RQ_OUT)    ? (rq_xcyc_q ? rq_xaddr_q : rq_m_q)
                   : (state_q == ST_LERP)   ? lp_j_q[AW-1:0]                // LERP: word j of both rows
                   : (state_q == ST_LOAD_A) ? a_ld_word_q + AW'(g_cwords)   // gather copy source
                   : dw_q                   ? AW'(dw_a_q >> 1)              // dw: tap j of channel m
                                            : AW'(kcnt_q >> 1);

  // When to consume the next word from the read stream (rd_pop -> rb_rd_q
  // advances): every load phase takes one word at a time as it arrives;
  // ST_MAC only needs a new word once the current one is exhausted.
  always_comb begin
    rd_pop = 1'b0;
    if (state_q == ST_LOAD_A) begin
      rd_pop = gather_q ? gf_push : rd_valid;
    end else if (state_q == RQ_LOAD_P || state_q == RQ_LOAD_ACC || state_q == RQ_LOAD_X
                 || state_q == RQ_LOAD_L || state_q == LN_LOAD_G || state_q == LN_LOAD_B
                 || state_q == RNG_LOAD_S || state_q == RNG_LOAD_B) begin
      rd_pop = rd_valid;
    end else if (state_q == ST_MAC) begin
      // Refill an empty buffer, or replace the buffer as its last byte is
      // consumed, so that a beat is never wasted waiting a cycle.
      rd_pop = rd_valid & (~wbuf_val_q | (wlast & adv));
    end
  end

  // The pair of weights wsel_q selects: int8 bytes 0,1 or 2,3 of wbuf_q, or
  // with int16 weights (CTRL.w16) the word's two halves.
  logic signed [15:0] wbyte, wbyte1;   // weights k and k+1
  always_comb begin
    if (w16_q) begin
      wbyte  = $signed(wbuf_q[15:0]) >>> wsh_q;    // CTRL.wsh
      wbyte1 = $signed(wbuf_q[31:16]) >>> wsh_q;
    end else if (wsel_q == 2'd0) begin
      wbyte  = 16'($signed(wbuf_q[7:0]));
      wbyte1 = 16'($signed(wbuf_q[15:8]));
    end else begin
      wbyte  = 16'($signed(wbuf_q[23:16]));
      wbyte1 = 16'($signed(wbuf_q[31:24]));
    end
  end
  // MAC pipeline, two weights (k, k+1) per cycle:
  //   s0  present the A-tile read address (combinational from kcnt_q)
  //   s1  the A word a_q arrives: a[k] in bits 15:0, a[k+1] in bits 31:16
  //   s2  a_s2 / a1_s2: the two halves, in fabric registers
  //   s3  DSP input registers (AREG, BREG)
  //   s4  DSP multiplier registers (MREG)
  //   s5  DSP output registers (PREG): the two products
  //   then the accumulator adds both products (in logic)
  logic              v_s1, v_s2, v_s3, v_s4;   // valid bit per stage (adv delayed by 1..4 cycles)
  logic              l_s1, l_s2, l_s3, l_s4, l_s5;   // the row's last k, beside v_s1 .. v_s5
  // v_s5 enables all NROWS*32 accumulator bits. max_fanout makes synthesis
  // copy the register, so no single net spans the whole lane array.
  (* max_fanout = 64 *) logic v_s5;
  logic signed [15:0] w_s1, w_s2, w_s3, w1_s1, w1_s2, w1_s3;   // weights k and k+1, pipelined to s3
  // keep: without it the DSP48 takes both a_s2 and the RAM read register
  // a_q as its input registers, and the row RAMs become LUT RAM.
  (* keep = "true" *) logic signed [15:0] a_s2 [NROWS], a1_s2 [NROWS];
  // s3..s5 map onto one DSP48 per product with all its registers. The
  // accumulator adds the two products in logic: left to itself, synthesis
  // tried to fold the three-input add into the DSPs and did not finish in
  // an hour.
  (* use_dsp = "yes" *) logic signed [15:0] a_s3 [NROWS], a1_s3 [NROWS];
  (* use_dsp = "yes" *) logic signed [31:0] m0_s4 [NROWS], m1_s4 [NROWS];
  (* use_dsp = "yes" *) logic signed [31:0] p0_s5 [NROWS], p1_s5 [NROWS];
  (* use_dsp = "no" *) logic signed [31:0] acc_q [NROWS]; // the running sum for each of the NROWS rows (this is C, in progress)
  // The shadow bank: a finished row's sums, written out by the drain
  // engine while the MAC runs the next row.
  (* use_dsp = "no" *) logic signed [31:0] dr_q [NROWS];
  logic              dr_go;      // a row's sums enter dr_q this cycle
  logic              dr_act_q;   // the drain engine is writing dr_q
  logic [15:0]       dm_q;       // the weight row in dr_q
  assign dr_go = v_s5 & l_s5;
  logic              acc_clr;        // synchronously clear all NROWS accumulators this cycle

  // Only the valid bits are reset here. The weight byte, A operand and
  // accumulator registers have no asynchronous reset on purpose. The DSP
  // hardware they map onto only supports a synchronous reset, and giving
  // them an asynchronous one would keep them out of the DSP and cost extra
  // logic and a longer path. The accumulators are cleared synchronously
  // instead, at job start and after every drain, so they never hold a
  // value a result depends on before then.
  // Shifts the "a MAC is happening" bit down the pipeline: adv (s0) -> v_s1 -> ... -> v_s5.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      v_s1 <= 1'b0;
      v_s2 <= 1'b0;
      v_s3 <= 1'b0;
      v_s4 <= 1'b0;
      v_s5 <= 1'b0;
      l_s1 <= 1'b0; l_s2 <= 1'b0; l_s3 <= 1'b0; l_s4 <= 1'b0; l_s5 <= 1'b0;
      dw_sel_s1 <= 1'b0;
    end else begin
      v_s1 <= adv;
      dw_sel_s1 <= adv & dw_q & dw_a_q[0];
      v_s2 <= v_s1;
      v_s3 <= v_s2;
      v_s4 <= v_s3;
      v_s5 <= v_s4;
      l_s1 <= klast; l_s2 <= l_s1; l_s3 <= l_s2; l_s4 <= l_s3; l_s5 <= l_s4;
    end
  end
  // Carries the two weights alongside v_s1 .. v_s3.
  always_ff @(posedge clk_i) begin
    w_s1    <= wbyte;
    w1_s1   <= wbyte1;
    w_s2    <= w_s1;
    w1_s2   <= w1_s1;
    w_s3    <= w_s2;
    w1_s3   <= w1_s2;
  end

  // One multiply-accumulate lane per tile row, replicated NROWS times; each
  // uses two DSP48E1 slices, one per product (A/B/M/P registers).
  for (genvar r = 0; r < int'(NROWS); r++) begin : gen_pe
    always_ff @(posedge clk_i) begin
      a_s2[r]  <= dw_sel_s1 ? $signed(a_q[r][31:16])   // dw: the tap's half
                            : $signed(a_q[r][15:0]);    // a[k]
      a1_s2[r] <= $signed(a_q[r][31:16]);    // a[k+1]
      a_s3[r]  <= a_s2[r];
      a1_s3[r] <= a1_s2[r];
      m0_s4[r] <= a_s3[r] * w_s3;
      m1_s4[r] <= a1_s3[r] * w1_s3;
      p0_s5[r] <= m0_s4[r];
      p1_s5[r] <= m1_s4[r];
      if (acc_clr)   acc_q[r] <= '0;
      else if (v_s5) acc_q[r] <= l_s5 ? '0 : acc_q[r] + p0_s5[r] + p1_s5[r];
      // a row's last products: its sum goes to the shadow bank, and
      // the accumulator starts the next row from zero
      if (dr_go)     dr_q[r]  <= acc_q[r] + p0_s5[r] + p1_s5[r];
    end
  end

  // -------------------------------------------------------------- drain phase
  //
  // n_rows_q words of accumulators. If statistics are on, two more words
  // follow: the max and the min of what was just drained, sent to s_ptr_q.
  // The extremes are tracked as the words go out. The stats words are
  // issued at least one cycle after the last accumulator, so they see it.

  logic [NRW:0]   t_q;          // output word inside the current run
  logic [31:0]    c_ptr_q;      // base of the current run
  logic [31:0]    s_ptr_q;      // where this row's {max, min} go
  logic [NRW:0]   n_wr;         // words to write this drain
  logic signed [31:0] acc_max_q, acc_min_q;  // running max/min of the accumulators drained so far
  logic           t_is_acc;     // t_q still indexes an accumulator (vs. the trailing stats words)

  assign n_wr     = {1'b0, n_rows_q} + (stats_en_q ? 2 : 0);
  assign t_is_acc = t_q < {1'b0, n_rows_q};
  assign drain_wr_req  = dr_act_q & (t_q != n_wr) & ~(onchip_q & t_is_acc);
  assign drain_wr_addr = t_is_acc ? c_ptr_q + 32'(t_q) * 32'd4
                                  : s_ptr_q + (t_q[0] ^ n_rows_q[0] ? 32'd4 : 32'd0);
  assign drain_wr_data = t_is_acc            ? dr_q[t_q[RW-1:0]]
                       : (t_q == {1'b0, n_rows_q}) ? acc_max_q : acc_min_q;

  // ------------------------------------------------------------ state machine

  logic pipe_idle;  // the MAC pipeline has fully drained (safe to start DRAIN)
  assign pipe_idle = ~v_s1 & ~v_s2 & ~v_s3 & ~v_s4 & ~v_s5;

  logic a_load_done;  // the A tile's last word (last row, last word) has just arrived
  assign a_load_done = ld_valid & (a_ld_row_q == (n_rows_q - 1'b1))
                                & (a_ld_word_q == (k_words - 1'b1));

  // Next-state logic. By default the FSM stays in its current state
  // (state_d = state_q). Each line below is the one condition that lets a
  // state finish and says which state comes next. Nothing else can move
  // the FSM out of a state.
  //
  //   ST_IDLE     Leaves once the CPU sets CTRL.start. Goes to RQ_LOAD_P
  //               for a requantisation job, or ST_LOAD_A for a GEMM job.
  //   ST_LOAD_A   Leaves once a_load_done: the tile's last word has
  //               arrived. Goes to ST_MAC.
  //   ST_MAC      Leaves once klast: the row's last weight has been used.
  //               Goes to ST_MAC_TAIL.
  //   ST_MAC_TAIL Leaves once pipe_idle: the MAC pipeline is empty. Goes
  //               to ST_DRAIN.
  //   ST_DRAIN    Leaves once t_q == n_wr: every output word of this row
  //               has been issued. If this was the last row of W (m_q is
  //               at its last value), goes to ST_FINISH. Otherwise goes
  //               back to ST_MAC for the next row.
  //   ST_FINISH   Leaves once wr_out_q == 0: every write has been
  //               acknowledged. Goes back to ST_IDLE.
  //
  //   RQ_LOAD_P   Leaves once rq_p_done: the parameter table has been
  //               fully read. Goes to RQ_LOAD_ACC.
  //   RQ_LOAD_ACC Leaves once rq_acc_done: the result chunk has been fully
  //               read. Goes to RQ_LOAD_X if CTRL.add is set, otherwise
  //               straight to RQ_OUT.
  //   RQ_LOAD_X   Leaves once rq_x_done: the residual chunk has been fully
  //               read. Goes to RQ_OUT.
  //   RQ_OUT      Leaves once rq_out_done: every output word has been
  //               written. Goes to ST_FINISH.
  always_comb begin
    state_d = state_q;
    unique case (state_q)
      ST_IDLE:     if (start_strobe)
                     state_d = start_requant ? (start_lut_load ? RQ_LOAD_L : start_dpar ? RQ_DPAR : RQ_LOAD_P)
                             : start_ln ? (start_lnb ? LN_PAR : RQ_LOAD_P)
        : (start_rng & start_rng_load) ? RNG_LOAD_S : ST_LOAD_A;
      RQ_LOAD_L:   if (lut_ld_done)      state_d = dpar_q ? RQ_DPAR : RQ_LOAD_P;
      ST_LOAD_A:   if (a_load_done)   state_d = lerp_q ? (vadd_q ? VA_OUT : ST_LERP) : ln_q ? LN_P1 : hlerp_q ? HL_OUT : ST_MAC;
      ST_LERP:     if (lp_done)                  state_d = ST_FINISH;   // LERP: last word issued
      ST_MAC:      if (klast && m_q == (m_len_q - 1'b1)) state_d = ST_MAC_TAIL;
      ST_MAC_TAIL: if (pipe_idle && !rowp_q) state_d = ST_FINISH;
      ST_FINISH:   if (wr_out_q == '0 && !rng_busy)   state_d = ST_IDLE;
      RQ_LOAD_P:   if (rq_p_done)        state_d = ln_q ? LN_LOAD_G : hlerp_q ? ST_LOAD_A : RQ_LOAD_ACC;
      RQ_LOAD_ACC: if (rq_acc_done)      state_d = add_q ? RQ_LOAD_X : RQ_OUT;
      RQ_LOAD_X:   if (rq_x_done)        state_d = RQ_OUT;
      RQ_OUT:      if (rq_out_done && !os_busy) state_d = (ostats_q | msums_q) ? RQ_STATS : ST_FINISH;
      RQ_STATS:    if (os_t_q == os_nw) state_d = ST_FINISH;
      LN_LOAD_G:   if (ln_ld_done)               state_d = LN_LOAD_B;
      LN_LOAD_B:   if (ln_ld_done)               state_d = ST_LOAD_A;
      LN_P1:       if (ln_p1_done)               state_d = ST_FINISH;
      LN_PAR:      if (ln_par_done)              state_d = LN_P2;
      LN_P2:       if (ln_p2_done)               state_d = ST_FINISH;
      RNG_LOAD_S:  if (rng_ld_done)              state_d = rng_b_addr_q != '0 ? RNG_LOAD_B : ST_LOAD_A;
      RNG_LOAD_B:  if (rng_ld_done)              state_d = ST_LOAD_A;
      RQ_DPAR:     if (dp_done)                  state_d = RQ_LOAD_ACC;
      HL_OUT:      if (hl_done)                  state_d = ST_FINISH;
      VA_OUT:      if (va_done)                  state_d = ST_FINISH;
      default:                           state_d = ST_IDLE;
    endcase
  end

  // Clear the accumulators at job start and for the next weight row while
  // the drain finishes. (Job start matters: they have no reset.)
  assign acc_clr = (state_q == ST_IDLE) & start_strobe;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q     <= ST_IDLE;
      busy_q      <= 1'b0;
      done_q      <= 1'b0;
      err_q       <= 1'b0;
      cycles_q    <= '0;
      w_addr_q    <= '0;
      c_stride_q  <= '0;
      k_len_q     <= '0;
      dw_q        <= 1'b0;
      pmax_q      <= 1'b0;
      mac_k_q     <= '0;
      m_len_q     <= '0;
      n_rows_q    <= '0;
      rd_addr_q   <= '0;
      rd_left_q   <= '0;
      rd_row_base_q  <= '0;
      rd_row_beats_q <= '0;
      rd_row_left_q  <= '0;
      rd_stride_q    <= '0;
      w_stride_q  <= '0;
      s_addr_q    <= '0;
      gather_q    <= 1'b0;
      add_q <= 1'b0; relu_q <= 1'b0; x_addr_q <= '0;
      clamp_q <= 1'b0; clamp_hi_q <= '0;
      lut_q <= 1'b0; lutint_q <= 1'b0; wsh_q <= '0; p_addr_q <= '0;
      a16_q <= 1'b0;
      w16_q <= 1'b0;
      ostats_q <= 1'b0;
      osums_q  <= 1'b0;
      onchip_q <= 1'b0;
      greuse_q <= 1'b0;
      grelu_q  <= 1'b0;
      lerp_q   <= 1'b0;
      ln_q     <= 1'b0;
      lnb_q    <= 1'b0;
      ln_cnt_q <= '0;
      rng_q <= 1'b0; rngl_q <= 1'b0; dpar_q <= 1'b0;
      rng_cnt_q <= '0; rng_hasb_q <= 1'b0;
      msums_q <= 1'b0; nparam_q <= 1'b0; sat16_q <= 1'b0; hlerp_q <= 1'b0; vadd_q <= 1'b0;
      rng_s_addr_q <= '0; rng_b_addr_q <= '0;
      // rq_m_q, rq_p_cnt_q and lut_cnt_q have no reset: they address block
      // RAMs (an asynchronous reset there is DRC REQP-1840), and every job
      // sets them before use.
      rq_xw_q <= '0;
      g_addr_q <= '0; g_h_q <= '0; g_w_q <= '0; g_ow_q <= '0; g_c_q <= '0;
      g_pitch_q <= '0;
      g_k_q <= '0; g_stride_q <= '0; g_pad_q <= '0; g_ky0_q <= '0; g_kx0_q <= '0; g_kpos_q <= '0;
      a_addr_q    <= '0;
      a_stride_q  <= '0;
      stats_en_q  <= 1'b0;
      s_ptr_q     <= '0;
      acc_max_q   <= '0;
      acc_min_q   <= '0;
      rq_n_q      <= '0;
      rq_p_sel_q  <= '0;
      rb_wr_q     <= '0;
      rb_rd_q     <= '0;
      retry_cnt_q     <= '0;
      retry_pending_q <= 1'b0;
      retry_n_q       <= '0;
      rb_cnt_q    <= '0;
      wr_out_q    <= '0;
      wr_src_q    <= '0;
      a_ld_word_q <= '0;
      a_ld_row_q  <= '0;
      wbuf_q      <= '0;
      wbuf_val_q  <= 1'b0;
      wsel_q      <= '0;
      kcnt_q      <= '0;
      dw_a_q      <= '0;
      m_q         <= '0;
      t_q         <= '0;
      dm_q        <= '0;
      dr_act_q    <= 1'b0;
      rowp_q      <= 1'b0;
      c_ptr_q     <= '0;
    end else begin
      state_q <= state_d;

      // Bus bookkeeping --------------------------------------------------
      if (issue_rd) begin
        rd_left_q <= rd_left_q - 32'd1;
        rb_wr_q   <= rb_wr_q + 1'b1;
        if (rd_row_left_q == 32'd1) begin
          // last beat of this row: jump to the start of the next one
          rd_addr_q      <= rd_row_base_q + rd_stride_q;
          rd_row_base_q  <= rd_row_base_q + rd_stride_q;
          rd_row_left_q  <= rd_row_beats_q;
        end else begin
          rd_addr_q      <= rd_addr_q + 32'd4;
          rd_row_left_q  <= rd_row_left_q - 32'd1;
        end
      end
      if (issue_wr) begin
        wr_src_q <= wr_src_q + 1'b1;
      end
      if (rd_pop) begin
        rb_rd_q <= rb_rd_q + 1'b1;
      end

      // Lost-response recovery ------------------------------------------
      // Remember the read in flight, and watch for its answer. Any response
      // or any issue restarts the clock; only genuine silence trips it.
      if (issue_retry) begin
        retry_pending_q <= 1'b0;
        retry_cnt_q     <= '0;
        retry_n_q       <= retry_n_q + 32'd1;
      end else if (retry_expired && (rb_cnt_q != '0) && !rb_val_q[rb_rd_q]) begin
        retry_pending_q <= 1'b1;
        retry_cnt_q     <= '0;
      end else if (issue_rd || rsp_rd || (rb_cnt_q == '0)) begin
        retry_cnt_q <= '0;
      end else begin
        retry_cnt_q <= retry_cnt_q + 32'd1;
      end
      unique case ({issue_rd, rd_pop})
        2'b10:   rb_cnt_q <= rb_cnt_q + 1'b1;
        2'b01:   rb_cnt_q <= rb_cnt_q - 1'b1;
        default: ;
      endcase
      unique case ({issue_wr, rsp_wr})
        2'b10:   wr_out_q <= wr_out_q + 1'b1;
        2'b01:   wr_out_q <= wr_out_q - 1'b1;
        default: ;
      endcase
      if (tl_host_i.d_valid & tl_host_i.d_error) err_q <= 1'b1;

      // Datapath ---------------------------------------------------------
      if (busy_q) cycles_q <= cycles_q + 32'd1;

      // Per-state datapath actions: this case implements what each state in
      // the FSM above actually does (as opposed to when it exits).
      unique case (state_q)
        ST_IDLE: begin
          // Latch every register the job needs (so software is free to
          // reprogram them for the *next* job as soon as this one starts),
          // and program the read engine to fetch the first stream: the A
          // tile for a GEMM, or the parameter table for a requant job.
          if (start_strobe) begin
            w_addr_q   <= reg2hw.w_addr.q;
            c_stride_q <= reg2hw.c_stride.q;
            k_len_q    <= KCW'(reg2hw.k_len.q);
            dw_q       <= start_dw & start_gather & ~start_requant;
            pmax_q     <= start_pmax;
            // dw: two k per tap, the tap count rounded up to even
            mac_k_q    <= (start_dw & start_gather & ~start_requant)
                          ? KCW'({reg2hw.g_conv.q[27:20] + 8'(reg2hw.g_conv.q[20]), 1'b0})
                          : KCW'(reg2hw.k_len.q);
            m_len_q    <= reg2hw.m_len.q;
            n_rows_q   <= NRW'(reg2hw.n_rows.q);
            c_ptr_q    <= reg2hw.c_addr.q;

            // A stride of 0 means "contiguous": one row length apart.
            w_stride_q <= (reg2hw.w_stride.q != 32'd0) ? reg2hw.w_stride.q
                                                       : start_w16 ? 32'(reg2hw.k_len.q) * 32'd2 : 32'(reg2hw.k_len.q);
            s_addr_q   <= reg2hw.s_addr.q;
            s_ptr_q    <= reg2hw.s_addr.q;
            a_addr_q   <= reg2hw.a_addr.q;
            a_stride_q <= reg2hw.a_stride.q;
            stats_en_q <= (reg2hw.s_addr.q != 32'd0) & ~start_requant & ~start_ln;
            gather_q   <= start_gather & ~start_requant & ~start_ln;
            add_q      <= start_add & start_requant;
            relu_q     <= start_relu & start_requant;
            clamp_q    <= reg2hw.rq_clamp.q[16] & start_requant;
            clamp_hi_q <= reg2hw.rq_clamp.q[15:0];
            lut_q      <= start_lut & start_requant;
            lutint_q   <= start_lutint & start_lut & start_requant;
            wsh_q      <= reg2hw.ctrl.wsh.q;
            a16_q      <= start_a16 & start_requant;
            w16_q      <= start_w16 & ~start_requant;
            ostats_q   <= start_ostats & start_requant;
            osums_q    <= start_osums & start_ostats & start_requant;
            onchip_q   <= start_onchip & ~start_ln;
            greuse_q   <= start_greuse & start_gather & ~start_requant;
            grelu_q    <= start_grelu & start_gather & ~start_requant;
            lerp_q     <= start_lerp & ~start_gather & ~start_requant & ~start_ln;
            ln_q       <= start_ln & ~start_requant;
            lnb_q      <= start_ln & start_lnb & ~start_requant;
            ln_cnt_q   <= '0;
            rng_q      <= start_rng & ~start_requant & ~start_ln & ~start_lerp;
            rngl_q     <= start_rng & start_rng_load & ~start_requant & ~start_ln & ~start_lerp;
            dpar_q     <= start_dpar & start_requant;
            msums_q    <= start_msums & start_requant;
            nparam_q   <= start_nparam & start_requant & ~start_dpar;
            sat16_q    <= start_sat16 & start_requant;
            hlerp_q    <= start_hlerp & start_requant;
            vadd_q     <= start_vadd & start_lerp & ~start_gather & ~start_requant & ~start_ln;
            rng_cnt_q  <= '0;
            rng_s_addr_q <= reg2hw.rng_s_addr.q;
            rng_b_addr_q <= reg2hw.rng_b_addr.q;
            if (start_rng & start_rng_load & ~start_requant & ~start_ln & ~start_lerp)
              rng_hasb_q <= reg2hw.rng_b_addr.q != 32'd0;
            p_addr_q   <= reg2hw.p_addr.q;
            lut_cnt_q  <= '0;
            x_addr_q   <= reg2hw.x_addr.q;
            g_addr_q   <= reg2hw.g_addr.q;
            g_h_q      <= reg2hw.g_geom.q[31:16];
            g_w_q      <= reg2hw.g_geom.q[15:0];
            g_ow_q     <= reg2hw.g_chan.q[31:16];
            g_c_q      <= reg2hw.g_chan.q[15:0];
            g_pitch_q  <= (reg2hw.g_pitch.q != 16'd0) ? reg2hw.g_pitch.q : reg2hw.g_chan.q[15:0];
            g_k_q      <= reg2hw.g_conv.q[3:0];
            g_stride_q <= reg2hw.g_conv.q[7:4];
            g_pad_q    <= reg2hw.g_conv.q[11:8];
            g_ky0_q    <= reg2hw.g_conv.q[15:12];
            g_kx0_q    <= reg2hw.g_conv.q[19:16];
            g_kpos_q   <= reg2hw.g_conv.q[27:20];
            rq_m_q     <= '0;
            rq_n_q     <= '0;
            rq_p_cnt_q <= '0;
            rq_p_sel_q <= '0;

            // A tile: n_rows rows of k/2 beats, starting at a_addr.
            rd_addr_q      <= reg2hw.a_addr.q;
            rd_row_base_q  <= reg2hw.a_addr.q;
            rd_row_beats_q <= 32'(reg2hw.k_len.q >> 1);
            rd_row_left_q  <= 32'(reg2hw.k_len.q >> 1);
            rd_stride_q    <= (reg2hw.a_stride.q != 32'd0) ? reg2hw.a_stride.q
                                                           : 32'(reg2hw.k_len.q) * 32'd2;
            // In gather mode nothing is issued until the walker hands over
            // the first run.
            rd_left_q      <= ((start_gather | (start_ln & start_lnb)) & ~start_requant) ? 32'd0
                            : 32'(reg2hw.n_rows.q) * 32'(reg2hw.k_len.q >> 1);

            if (start_rng & start_rng_load & ~start_requant & ~start_ln & ~start_lerp) begin
              // Range table first: 2 words per weight row, contiguous.
              rd_addr_q      <= reg2hw.rng_s_addr.q;
              rd_row_base_q  <= reg2hw.rng_s_addr.q;
              rd_row_beats_q <= 32'(reg2hw.m_len.q) * 32'd2;
              rd_row_left_q  <= 32'(reg2hw.m_len.q) * 32'd2;
              rd_stride_q    <= 32'(reg2hw.m_len.q) * 32'd8;
              rd_left_q      <= 32'(reg2hw.m_len.q) * 32'd2;
            end
            if (start_requant | (start_ln & ~start_lnb)) begin
              // Parameter table first: 3 words per row m, contiguous
              // (LayerNorm A: per token).
              rd_addr_q      <= reg2hw.p_addr.q;
              rd_row_base_q  <= reg2hw.p_addr.q;
              rd_row_beats_q <= 32'(start_nparam ? 16'(reg2hw.n_rows.q) : reg2hw.m_len.q) * 32'd3;
              rd_row_left_q  <= 32'(start_nparam ? 16'(reg2hw.n_rows.q) : reg2hw.m_len.q) * 32'd3;
              rd_stride_q    <= 32'(start_nparam ? 16'(reg2hw.n_rows.q) : reg2hw.m_len.q) * 32'd12;
              rd_left_q      <= (start_dpar & start_requant) ? 32'd0 : 32'(start_nparam ? 16'(reg2hw.n_rows.q) : reg2hw.m_len.q) * 32'd3;
              if (start_lut_load & start_requant) begin
                // Lookup table first: 8192 contiguous words, or 256 for
                // the interpolating table (CTRL.lutint).
                rd_addr_q      <= reg2hw.lut_addr.q;
                rd_row_base_q  <= reg2hw.lut_addr.q;
                rd_row_beats_q <= start_lutint ? 32'd256 : 32'd8192;
                rd_row_left_q  <= start_lutint ? 32'd256 : 32'd8192;
                rd_stride_q    <= 32'd32768;
                rd_left_q      <= start_lutint ? 32'd256 : 32'd8192;
              end
            end

            a_ld_word_q <= '0;
            a_ld_row_q  <= '0;
            kcnt_q      <= '0;
            dw_a_q      <= '0;
            m_q         <= '0;
            t_q         <= '0;
            dm_q        <= '0;
            wbuf_val_q  <= 1'b0;
            wsel_q      <= '0;
            busy_q      <= 1'b1;
            done_q      <= 1'b0;
            err_q       <= 1'b0;
            cycles_q    <= '0;
          end
        end

        ST_LOAD_A: begin
          // Walk a_ld_row_q/a_ld_word_q over the tile as words arrive; once
          // the last one lands, reprogram the read engine for the W stream.
          if (ld_valid) begin
            if (a_ld_word_q == (k_words - 1'b1)) begin
              a_ld_word_q <= '0;
              a_ld_row_q  <= a_ld_row_q + 1'b1;
            end else begin
              a_ld_word_q <= a_ld_word_q + 1'b1;
            end
          end
          if (gather_q && gi_handover) begin
            // next in-bounds run of the gather: C/2 beats, contiguous
            rd_addr_q      <= gi_addr_q;
            rd_row_base_q  <= gi_addr_q;
            rd_row_beats_q <= 32'(g_cwords);
            rd_row_left_q  <= 32'(g_cwords);
            rd_stride_q    <= 32'(g_cwords) * 32'd4;
            rd_left_q      <= 32'(g_cwords);
          end
          if (a_load_done && !lerp_q && !ln_q && !hlerp_q) begin   // LERP, LN, HLERP: no weights
            // Reprogram the read engine for the weight stream: M rows of
            // K/4 beats, read exactly once for the whole tile.
            rd_addr_q      <= w_addr_q;
            rd_row_base_q  <= w_addr_q;
            rd_row_beats_q <= (w16_q ? 32'(mac_k_q >> 1) : 32'(mac_k_q >> 2));
            rd_row_left_q  <= (w16_q ? 32'(mac_k_q >> 1) : 32'(mac_k_q >> 2));
            rd_stride_q    <= w_stride_q;
            rd_left_q      <= 32'(m_len_q) * (w16_q ? 32'(mac_k_q >> 1) : 32'(mac_k_q >> 2));
          end
        end

        ST_MAC: begin
          // Advance the byte selector through wbuf_q, refilling it from the
          // read stream every 4th byte; reset k and the drain index when
          // the row's last k has been consumed.
          if (adv) begin
            kcnt_q <= kcnt_q + KCW'(2);
            if (wlast) begin
              wsel_q <= '0;
              if (rd_valid) wbuf_q     <= rd_data;
              else          wbuf_val_q <= 1'b0;
            end else begin
              wsel_q <= wsel_q + 1'b1;
            end
          end else if (rd_valid && !wbuf_val_q) begin
            wbuf_q     <= rd_data;
            wbuf_val_q <= 1'b1;
            wsel_q     <= '0;
          end
          if (adv) dw_a_q <= dw_a_q + KCW'(g_c_q);
          if (klast) begin
            kcnt_q <= '0;
            m_q    <= m_q + 1'b1;
            dw_a_q <= KCW'(m_q + 1'b1);   // tap 0 of the next channel
          end
        end


        // ---- requantisation job -------------------------------------------
        RQ_STATS: begin
          // the statistics words (os_t_q, below)
        end
        RQ_LOAD_L: begin
          // One table word per beat; then the parameter table, as a job
          // without a table load starts with.
          if (rd_valid) lut_cnt_q <= lut_cnt_q + 1'b1;
          if (lut_ld_done) begin
            rd_addr_q      <= p_addr_q;
            rd_row_base_q  <= p_addr_q;
            rd_row_beats_q <= 32'(nparam_q ? 16'(n_rows_q) : m_len_q) * 32'd3;
            rd_row_left_q  <= 32'(nparam_q ? 16'(n_rows_q) : m_len_q) * 32'd3;
            rd_stride_q    <= 32'(nparam_q ? 16'(n_rows_q) : m_len_q) * 32'd12;
            rd_left_q      <= dpar_q ? 32'd0 : 32'(nparam_q ? 16'(n_rows_q) : m_len_q) * 32'd3;
          end
        end
        RQ_LOAD_P: begin
          // Walk rq_p_sel_q/rq_p_cnt_q over the incoming {mult,shift,bias}
          // words; once the last row's triple has arrived, reprogram the
          // read engine to fetch the acc chunk next.
          if (rd_valid) begin
            // words arrive mult, shift, bias for row 0, then row 1, ...
            if (rq_p_sel_q == 2'd2) begin
              rq_p_sel_q <= 2'd0;
              rq_p_cnt_q <= rq_p_cnt_q + 1'b1;
            end else begin
              rq_p_sel_q <= rq_p_sel_q + 1'b1;
            end
          end
          if (rq_p_done) begin
            // acc chunk: M_LEN rows of N_ROWS words, rows A_STRIDE apart
            rd_addr_q      <= a_addr_q;
            rd_row_base_q  <= a_addr_q;
            rd_row_beats_q <= (a16_q ? 32'(n_rows_q >> 1) : 32'(n_rows_q));
            rd_row_left_q  <= (a16_q ? 32'(n_rows_q >> 1) : 32'(n_rows_q));
            rd_stride_q    <= a_stride_q;
            rd_left_q      <= onchip_q ? 32'd0 : 32'(m_len_q) * (a16_q ? 32'(n_rows_q >> 1) : 32'(n_rows_q));
            rq_m_q <= '0;
            rq_n_q <= '0;
          end
          if (rq_p_done && hlerp_q) begin
            // HLERP: the source row next, one pixel per tile row
            rd_addr_q      <= a_addr_q;
            rd_row_base_q  <= a_addr_q;
            rd_row_beats_q <= 32'(k_len_q >> 1);
            rd_row_left_q  <= 32'(k_len_q >> 1);
            rd_stride_q    <= (a_stride_q != 32'd0) ? a_stride_q : 32'(k_len_q) * 32'd2;
            rd_left_q      <= 32'(n_rows_q) * 32'(k_len_q >> 1);
          end
          if (rq_p_done && ln_q) begin
            // LayerNorm A: gamma next, one int32 per channel
            rd_addr_q      <= w_addr_q;
            rd_row_base_q  <= w_addr_q;
            rd_row_beats_q <= 32'(k_len_q);
            rd_row_left_q  <= 32'(k_len_q);
            rd_stride_q    <= 32'(k_len_q) * 32'd4;
            rd_left_q      <= 32'(k_len_q);
          end
        end

        RNG_LOAD_S, RNG_LOAD_B: begin
          // two words per row; then the biases, or the A tile
          if (rd_valid) rng_cnt_q <= rng_cnt_q + 1'b1;
          if (rng_ld_done) begin
            rng_cnt_q <= '0;
            if (state_q == RNG_LOAD_S && rng_b_addr_q != '0) begin
              rd_addr_q      <= rng_b_addr_q;
              rd_row_base_q  <= rng_b_addr_q;
              rd_row_beats_q <= 32'(m_len_q) * 32'd2;
              rd_row_left_q  <= 32'(m_len_q) * 32'd2;
              rd_stride_q    <= 32'(m_len_q) * 32'd8;
              rd_left_q      <= 32'(m_len_q) * 32'd2;
            end else begin
              // the A tile, as ST_IDLE programs it for a job without the table
              rd_addr_q      <= a_addr_q;
              rd_row_base_q  <= a_addr_q;
              rd_row_beats_q <= 32'(k_len_q >> 1);
              rd_row_left_q  <= 32'(k_len_q >> 1);
              rd_stride_q    <= (a_stride_q != 32'd0) ? a_stride_q : 32'(k_len_q) * 32'd2;
              rd_left_q      <= gather_q ? 32'd0 : 32'(n_rows_q) * 32'(k_len_q >> 1);
            end
          end
        end

        RQ_DPAR: begin
          if (dp_done) begin
            // acc chunk, as after RQ_LOAD_P
            rd_addr_q      <= a_addr_q;
            rd_row_base_q  <= a_addr_q;
            rd_row_beats_q <= (a16_q ? 32'(n_rows_q >> 1) : 32'(n_rows_q));
            rd_row_left_q  <= (a16_q ? 32'(n_rows_q >> 1) : 32'(n_rows_q));
            rd_stride_q    <= a_stride_q;
            rd_left_q      <= onchip_q ? 32'd0 : 32'(m_len_q) * (a16_q ? 32'(n_rows_q >> 1) : 32'(n_rows_q));
            rq_m_q <= '0;
            rq_n_q <= '0;
          end
        end

        LN_LOAD_G, LN_LOAD_B: begin
          // one channel per word; then beta, then the tile
          if (rd_valid) ln_cnt_q <= ln_cnt_q + 1'b1;
          if (ln_ld_done) begin
            ln_cnt_q <= '0;
            if (state_q == LN_LOAD_G) begin
              rd_addr_q      <= x_addr_q;
              rd_row_base_q  <= x_addr_q;
              rd_row_beats_q <= 32'(k_len_q);
              rd_row_left_q  <= 32'(k_len_q);
              rd_stride_q    <= 32'(k_len_q) * 32'd4;
              rd_left_q      <= 32'(k_len_q);
            end else begin
              rd_addr_q      <= a_addr_q;
              rd_row_base_q  <= a_addr_q;
              rd_row_beats_q <= 32'(k_len_q >> 1);
              rd_row_left_q  <= 32'(k_len_q >> 1);
              rd_stride_q    <= (a_stride_q != 32'd0) ? a_stride_q : 32'(k_len_q) * 32'd2;
              rd_left_q      <= 32'(n_rows_q) * 32'(k_len_q >> 1);
            end
          end
        end

        RQ_LOAD_ACC: begin
          // Walk rq_m_q (row, outer) / rq_n_q (column, inner) over the
          // incoming acc words, matching the write-side transpose above.
          if (acc_valid) begin
            if (rq_n_q == n_rows_q - (a16_q ? NRW'(2) : NRW'(1))) begin
              rq_n_q <= '0;
              rq_m_q <= rq_m_q + 1'b1;
            end else begin
              rq_n_q <= rq_n_q + (a16_q ? NRW'(2) : NRW'(1));
            end
          end
          if (rq_acc_done) begin
            rq_m_q <= '0;
            rq_n_q <= '0;
            rq_xw_q <= '0;
            if (add_q) begin
              // residual chunk: N_ROWS rows of M_LEN/2 words, C_STRIDE apart
              rd_addr_q      <= x_addr_q;
              rd_row_base_q  <= x_addr_q;
              rd_row_beats_q <= 32'(rq_xwords);
              rd_row_left_q  <= 32'(rq_xwords);
              rd_stride_q    <= c_stride_q;
              rd_left_q      <= 32'(n_rows_q) * 32'(rq_xwords);
            end
          end
        end

        RQ_LOAD_X: begin
          // Walk rq_n_q (row, outer) / rq_xw_q (word, inner) over the
          // residual words: they are already [n][m], so no transpose.
          if (rd_valid) begin
            if (rq_xw_q == rq_xwords - 1'b1) begin
              rq_xw_q <= '0;
              rq_n_q  <= rq_n_q + 1'b1;
            end else begin
              rq_xw_q <= rq_xw_q + 1'b1;
            end
          end
          if (rq_x_done) begin
            rq_m_q <= '0;
            rq_n_q <= '0;
          end
        end

        RQ_OUT: begin
          // Walk rq_m_q (inner) / rq_n_q (outer) over the output elements,
          // one per cycle while the output path has room (rq_adv).
          if (rq_adv) begin
            if (rq_m_q == rq_mlen - 1'b1) begin
              rq_m_q <= '0;
              rq_n_q <= rq_n_q + 1'b1;
            end else begin
              rq_m_q <= rq_m_q + 1'b1;
            end
          end
        end

        ST_FINISH: begin
          // Wait for the last outstanding write to be acked, then report done.
          if (wr_out_q == '0 && !rng_busy) begin
            busy_q <= 1'b0;
            done_q <= 1'b1;
          end
        end

        default: ;
      endcase

      // Drain engine, beside ST_MAC and ST_MAC_TAIL: writes the row in
      // the shadow bank dr_q (to memory or the result RAM), then its
      // statistics words, tracking max and min as the words go out.
      if (dr_go) dr_act_q <= 1'b1;
      if (dr_act_q) begin
        if (issue_wr | (onchip_q & t_is_acc & (t_q != n_wr))) begin
          t_q <= t_q + 1'b1;
          if (t_is_acc) begin
            if (t_q == '0 || $signed(drain_wr_data) > acc_max_q) acc_max_q <= drain_wr_data;
            if (t_q == '0 || $signed(drain_wr_data) < acc_min_q) acc_min_q <= drain_wr_data;
          end
        end
        if (t_q == n_wr) begin
          dr_act_q <= 1'b0;
          rowp_q   <= 1'b0;
          dm_q     <= dm_q + 1'b1;
          c_ptr_q  <= c_ptr_q + c_stride_q;
          s_ptr_q  <= s_ptr_q + 32'd8;
          // Leaving t_q at n_rows_q would index a sum whose A-tile row
          // was never loaded when the tile is partial (n_rows < NROWS).
          t_q      <= '0;
        end
      end
      if (klast) rowp_q <= 1'b1;
    end
  end
