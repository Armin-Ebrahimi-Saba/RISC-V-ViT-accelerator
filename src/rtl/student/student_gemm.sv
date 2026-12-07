// SPDX-License-Identifier: CC0-1.0
// SPDX-FileCopyrightText: 2026 RVLab Student Project
//
// GEMM accelerator for the Depth-Anything V2 engine.
// -------------------------------------------------------------------------
//
// The network spends most of its time in one function: dav2_qgemm(). This
// function computes a matrix multiply:
//
//   C[m][t] = sum_k A[t][k] * W[m][k]      A: int16, W: int8, C: int32
//
// The CPU is a plain scalar core with no SIMD. It needs several cycles for
// each multiply-accumulate. This block does NROWS of them per cycle
// instead. It keeps NROWS rows of A on chip and streams the much larger W
// matrix past them once.
//
// One job processes one NROWS-row tile of A against all of W. It has three
// phases:
//
//   1. LOAD_A  Read the A tile, NROWS rows by K columns of int16, from
//              memory into NROWS private block RAMs, one per row.
//   2. MAC     Stream W as a flat sequence of bytes. Each 32-bit beat
//              carries four int8 weights. Each weight is broadcast to all
//              NROWS multipliers, and each multiplier pairs it with its own
//              row of A. One weight row takes K cycles and produces NROWS
//              int32 sums.
//   3. DRAIN   Write one row's NROWS sums to memory, then start the next
//              weight row.
//
// A, W and C are all read and written in sequential order. This suits the
// direct-mapped DDR3 cache in front of them.
//
// Three extra features build on this same loop.
//
//   Row statistics. If S_ADDR is set, DRAIN also writes each row's maximum
//   and minimum to S_ADDR + m*8. Requantisation needs this range. Without
//   this feature, software had to read the whole result matrix again just
//   to find it.
//
//   Gather mode (CTRL.gather). A convolution is a GEMM where the A matrix
//   is an im2col patch matrix. For every output pixel, this matrix holds
//   the input pixels under the kernel, laid end to end, with zeros where
//   the kernel goes past the image edge. Software used to build this
//   matrix in DDR3 first. In gather mode, the A-load instead walks the
//   output pixels and kernel positions itself. It reads each in-bounds
//   pixel run straight from the source image, and writes zeros for the
//   out-of-bounds ones. The tile RAM ends up holding the same patch matrix,
//   but nothing was copied to DDR3 first.
//
//   Requantisation job (CTRL.requant). A second mode. It turns the int32
//   result into int16 activations, using a multiplier, shift and bias per
//   row. This is the same arithmetic the C code uses, bit for bit. This
//   used to run on the CPU, at a large cost per element. Here it reads a
//   chunk of the result, transposed, into the tile RAM, and streams two
//   int16 values out per cycle. Two more optional steps can follow: an add
//   to a residual tensor, and a ReLU.
//
// The bus is the real bottleneck, not the multiplier array. One 32-bit beat
// feeds 4*NROWS multiply-accumulates. At NROWS=128, the array can only stay
// fed if reads are pipelined. To hide DDR3 latency, the read side keeps up
// to OUTSTANDING requests in flight. A small reorder buffer, indexed by the
// bus source ID, puts their responses back in order.
//
// The register map and software contract are in
// src/design/reggen/student_gemm.hjson.
//
// Where this fits
// ---------------
//
//   src/rtl/student/student.sv           instantiates this block: register
//                                        window + host bus port
//   src/design/reggen/student_gemm.hjson the register map (generates
//                                        student_gemm_reg_top / _reg_pkg)
//   src/sw/project/dav2_accel.c          the driver: splits a GEMM into
//                                        NROWS-row jobs, polls STATUS
//   src/tb/student_gemm_tb.sv            module test, ideal memory
//   src/tb/student_gemm_ddrpath_tb.sv    same, through the real DDR3 cache
//   src/tb/student_gemm_droprsp_tb.sv    proves the lost-response retry works
//
// Words used below: a "beat" is one 32-bit TL-UL transfer. A "tile" is the
// NROWS rows of A that one job processes. A "MAC" is one
// multiply-accumulate. "Requantisation" scales int32 accumulators back down
// to int16 activations.

module student_gemm #(
  // Number of activation rows in the tile. This is also the number of
  // multipliers, and the number of MACs done per cycle.
  parameter int unsigned NROWS       = 16,
  // Largest supported reduction length K. The model needs at least 1536.
  parameter int unsigned KMAX        = 2048,
  // Number of read requests that can be in flight at once. Also used as
  // the write-ack credit. Must be a power of two.
  parameter int unsigned OUTSTANDING = 8,
  // Reads allowed in flight at once. Must be at most OUTSTANDING. The
  // DDR3 cache on this board can drop a response if it arrives while this
  // block is busy with something else. RETRY_CYCLES below recovers from
  // that loss, so this can safely run at the full OUTSTANDING depth.
  parameter int unsigned MAX_INFLIGHT = OUTSTANDING,
  // How long an outstanding read may go unanswered before it is sent
  // again. This exists because the DDR3 cache can drop a response, as
  // described above. Zero turns this recovery off. The value must be
  // longer than normal memory latency, so it never fires on a read that is
  // simply slow. 2048 cycles is 41 microseconds at 50 MHz.
  parameter int unsigned RETRY_CYCLES = 32'd2048,
  // Do not enable. If reads and writes are never allowed to be outstanding
  // at the same time, the block deadlocks in ST_DRAIN: it cannot issue the
  // drain's write until a queued weight read is consumed, but that read is
  // only consumed once the next MAC phase starts. This parameter is kept
  // only to document that dead end.
  parameter bit          STRICT_SERIAL = 1'b0
) (
  input logic clk_i,   // system clock; everything below is synchronous to this edge
  input logic rst_ni,  // active-low asynchronous reset

  // Register interface (device): the CPU's writes/reads of this block's own
  // registers (addresses, strides, K/M, CTRL, STATUS, ...) land here.
  input  tlul_pkg::tl_h2d_t tl_i,    // CPU -> block: register requests
  output tlul_pkg::tl_d2h_t tl_o,    // block -> CPU: register responses

  // Memory interface (host): this block acting as a bus master, reading A
  // and W and writing C directly, without the CPU's involvement.
  input  tlul_pkg::tl_d2h_t tl_host_i,  // DDR3 path -> block: read data / write acks
  output tlul_pkg::tl_h2d_t tl_host_o   // block -> DDR3 path: read/write requests
);
  import student_gemm_reg_pkg::*;

  // Derived widths
  localparam int unsigned KWORDS = KMAX / 2;              // 32-bit words per row
  localparam int unsigned AW     = $clog2(KWORDS);        // A-tile word address
  localparam int unsigned KCW    = $clog2(KMAX + 1);      // k counter
  localparam int unsigned RW     = $clog2(NROWS);         // row index
  localparam int unsigned NRW    = RW + 1;                // row count (0..NROWS)
  localparam int unsigned SW     = $clog2(OUTSTANDING);   // reorder slot index
  localparam int unsigned CW     = SW + 1;                // credit counters

  // ---------------------------------------------------------------- registers

  student_gemm_reg2hw_t reg2hw;  // register file -> this block: what the CPU wrote
  student_gemm_hw2reg_t hw2reg;  // this block -> register file: what the CPU reads back

  student_gemm_reg_top reg_top_i (
    .clk_i,
    .rst_ni,
    .tl_i,
    .tl_o,
    .reg2hw,
    .hw2reg,
    .devmode_i('1)
  );

  logic busy_q, done_q, err_q;  // STATUS bits: job running / job finished / bus error seen
  logic [31:0] cycles_q;        // cycle counter, running while busy_q, for CYCLES

  assign hw2reg.status.d = {err_q, done_q, busy_q};        // STATUS register readback
  assign hw2reg.caps.d   = {8'd255, 4'b1111, 12'(KMAX), 8'(NROWS)};   // CAPS: what this instance supports
  assign hw2reg.cycles.d = cycles_q;                       // CYCLES register readback

  logic start_strobe, start_requant, start_gather;
  // One-cycle pulse the instant the CPU writes CTRL.start=1: the signal that
  // kicks the FSM out of ST_IDLE.
  assign start_strobe  = reg2hw.ctrl.start.qe & reg2hw.ctrl.start.q;
  // Which job to run: 1 = requantisation, 0 = a plain GEMM tile. Only
  // meaningful the same cycle as start_strobe, so it is latched below.
  assign start_requant = reg2hw.ctrl.requant.q;   // sampled with start
  assign start_gather  = reg2hw.ctrl.gather.q;
  logic start_greuse;
  assign start_greuse  = reg2hw.ctrl.greuse.q;    // gather: reuse the left taps
  logic start_grelu;
  logic start_lerp;
  assign start_lerp    = reg2hw.ctrl.lerp.q;      // GEMM-type job: LERP instead
  assign start_grelu   = reg2hw.ctrl.grelu.q;     // gather: ReLU on the image    // GEMM job: A tile via the gather walkers
  logic start_add, start_relu;
  assign start_add     = reg2hw.ctrl.add.q;       // requant job: add a residual
  assign start_relu    = reg2hw.ctrl.relu.q;      // requant job: clamp the output at 0
  logic start_lut, start_lut_load;
  assign start_lut      = reg2hw.ctrl.lut.q;      // requant job: map the output through the LUT
  assign start_lut_load = reg2hw.ctrl.lut_load.q; // requant job: load the LUT first
  logic start_lutint;
  assign start_lutint   = reg2hw.ctrl.lutint.q;   // requant job: interpolating table
  logic start_a16;
  assign start_a16      = reg2hw.ctrl.a16.q;      // requant job: int16 input
  logic start_w16;
  assign start_w16      = reg2hw.ctrl.w16.q;      // GEMM job: int16 weights
  logic start_ostats;
  assign start_ostats   = reg2hw.ctrl.ostats.q;
  logic start_osums;
  assign start_osums    = reg2hw.ctrl.osums.q;    // with ostats: row sums too   // requant job: output row statistics
  logic start_ln, start_lnb;
  logic start_rng, start_rng_load, start_dpar;
  logic start_msums, start_nparam, start_sat16;
  logic start_hlerp;
  logic start_vadd;
  assign start_vadd   = reg2hw.ctrl.vadd.q;      // with lerp: a vector add
  assign start_hlerp  = reg2hw.ctrl.hlerp.q;     // requant type: horizontal interpolation
  assign start_msums  = reg2hw.ctrl.msums.q;     // requant: column sums to S_ADDR
  assign start_nparam = reg2hw.ctrl.nparam.q;    // requant: parameters per output row n
  assign start_sat16  = reg2hw.ctrl.sat16.q;     // requant: saturate at +-32767
  assign start_rng      = reg2hw.ctrl.rng.q;      // GEMM: row ranges into RNG_VMAX/VMIN
  assign start_rng_load = reg2hw.ctrl.rng_load.q; // ... loading the table first
  assign start_dpar     = reg2hw.ctrl.dpar.q;     // requant: parameters from the table
  assign start_ln      = reg2hw.ctrl.ln.q;       // LayerNorm job, phase A
  assign start_lnb     = reg2hw.ctrl.lnb.q;      // ... phase B
  logic start_onchip;
  assign start_onchip   = reg2hw.ctrl.onchip.q;   // results in the on-chip RAM
  logic start_dw;
  assign start_dw       = reg2hw.ctrl.dw.q;       // gather: a depthwise convolution
  logic start_pmax;
  assign start_pmax     = reg2hw.ctrl.pmax.q;     // vadd / hlerp: maximum (max pooling)

  // Configuration snapshot, taken when a job starts so software may reprogram
  // the registers for the next tile while this one runs.
  logic [31:0]    w_addr_q;                  // GEMM: base address of the W matrix
  logic [31:0]    c_stride_q;                // bytes from one output row of C to the next
  logic [31:0]    w_stride_q;                // bytes between W rows, never 0 here
  logic [31:0]    s_addr_q;                  // per-row stats stream (0 = off)
  logic [31:0]    a_addr_q, a_stride_q;      // requant job: acc chunk
  logic [KCW-1:0] k_len_q;                   // GEMM: reduction length K, this job
  // Depthwise mode (CTRL.dw). The tile holds the full im2col patch, but
  // weight row m only meets the taps of channel m: k = j*C + m. The weight
  // stream carries each tap as an int8 pair (w_j, 0), so the MAC loop runs
  // unchanged on mac_k_q = 2 * taps; only the tile read address differs.
  logic           dw_q;
  logic           pmax_q;                    // CTRL.pmax: vadd and hlerp take the maximum
  logic [KCW-1:0] mac_k_q;                   // MAC length: k_len_q, or 2 * even taps
  logic [KCW-1:0] dw_a_q;                    // dw: tile element j*C + m of this MAC
  logic           dw_sel_s1;                 // dw: that element is the word's high half
  logic [15:0]    m_len_q;                   // number of W rows (GEMM) / chunk rows (requant)
  logic [NRW-1:0] n_rows_q;                  // number of A-tile rows actually in use (<= NROWS)
  logic           stats_en_q;                // s_addr_q != 0, GEMM jobs
  logic           gather_q;                  // A tile comes from the gather walkers
  // Requant epilogue (snapshot at start): residual add and ReLU.
  logic           add_q, relu_q;
  logic           clamp_q;                   // RQ_CLAMP bit 16: an upper limit after the ReLU
  logic signed [15:0] clamp_hi_q;            // RQ_CLAMP bits 15:0
  logic [31:0]    x_addr_q;                  // residual chunk, rows C_STRIDE apart
  logic [31:0]    add_mx_q, add_mh_q;        // multipliers for residual and value
  logic [5:0]     add_sx_q, add_sh_q;        // their shifts
  // Requant lookup table (CTRL.lut, CTRL.lut_load): out = LUT[v + 8192].
  logic           lut_q;                     // map the output through the table
  logic           lutint_q;                  // ... a 257-point interpolating table
  logic [3:0]     wsh_q;                     // int16 weights: arithmetic right shift
  logic [31:0]    p_addr_q;                  // parameter table, read after a table load
  logic [12:0]    lut_cnt_q;                 // table load: word being filled
  logic           lut_ld_done;               // table load: the last word has arrived
  logic           a16_q;                     // requant input is int16, two per word
  logic           w16_q;                     // GEMM weights are int16, two per word
  logic           osums_q;                   // requant: ... and its sum and sum of squares
  logic           ostats_q;                  // requant: write each output row's {max, min}
  logic           onchip_q;                  // GEMM: drain to / requant: load from the result RAM
  localparam int unsigned CRW = 131072;      // result RAM words (128 BRAM36)
  localparam int unsigned CRA = $clog2(CRW);
  logic [31:0]    cr_rdata_q;                // result RAM: the word read for the load
  logic           cr_v_q;                    // cr_rdata_q holds the next input word
  logic [31:0]    cr_rdata2_q;               // ... one stage later, near the tile RAM
  logic           cr_v2_q;
  logic           acc_valid;                 // requant load: an input word arrives
  // Gather parameters (snapshot at start) and the walker signals the read
  // engine and the A-load writer use; the walkers themselves are further down.
  logic [31:0]    g_addr_q;
  logic [15:0]    g_h_q, g_w_q, g_ow_q, g_c_q;
  logic [15:0]    g_pitch_q;                 // G_PITCH: channels per pixel in memory (0 -> C)
  logic [3:0]     g_k_q, g_stride_q, g_pad_q, g_ky0_q, g_kx0_q;
  logic [7:0]     g_kpos_q;
  logic [15:0]    g_cwords;                  // beats per kernel position
  logic           greuse_q;                  // CTRL.greuse, sampled at start
  logic           grelu_q;                   // CTRL.grelu, sampled at start
  logic           lerp_q;                    // CTRL.lerp: a LERP job
  logic           ln_q, lnb_q;               // CTRL.ln (phase A), with CTRL.lnb phase B
  logic           ln_ld_done;                // gamma / beta load: last word arrived
  logic           ln_p1_done, ln_par_done, ln_p2_done;
  logic           ln_issue;                  // an element enters the LN pipeline
  logic           ly_busy, par_busy;         // Y unit / parameter unit working
  logic [11:0]    ln_cnt_q;                  // gamma / beta load: channel
  logic           rng_q, rngl_q, dpar_q;     // CTRL.rng, rng_load, dpar
  logic           msums_q, nparam_q, sat16_q; // CTRL.msums, nparam, sat16
  logic           hlerp_q;                   // CTRL.hlerp
  logic           vadd_q, va_done, va_push;  // CTRL.vadd: the job, finished, a word
  logic [AW-1:0]  va_c_q;                    // VA_OUT: the word read
  logic [31:0]    va_optr_q, va_o5;
  logic signed [15:0] va_m5, va_n5;          // the two lanes, for RQ_AMAX
  logic           hl_done, hl_push;          // HL_OUT: finished, a word to queue
  logic [AW-1:0]  hl_j_q, hl_c_q;            // HL_OUT: output pixel, word
  logic [31:0]    hl_optr_q, hl_o3;
  logic [AW-1:0]  rq_pcnt;                   // parameter rows of the job
  logic           rng_ld_done, rng_busy, dp_done;
  logic           rng_hasb_q;                // the table has biases
  logic [12:0]    rng_cnt_q;                 // table load: word
  logic [31:0]    rng_s_addr_q, rng_b_addr_q;
  logic           g_reuse_ok;                // tap reuse applies to this job
  logic           gw_inb;                    // writer: current position in bounds
  logic           gi_handover;               // issuer: a run is ready for the read engine
  logic [31:0]    gi_addr_q;                 // its address

  // ------------------------------------------------------------- control FSM

  // The ten states of the FSM. The first six run a GEMM job. The four
  // RQ_ states run a requantisation job instead.
  //
  //   ST_IDLE     Nothing is running. The FSM waits here for CTRL.start.
  //   ST_LOAD_A   Reads the A tile from memory into the tile RAM.
  //   ST_MAC      Reads one row of W and multiplies it against the tile,
  //               one weight at a time.
  //   ST_MAC_TAIL The last weight of the row has been read, but the MAC
  //               pipeline still has values in it. Waits for it to empty.
  //   ST_DRAIN    Writes this row's results (and, if enabled, its
  //               statistics) to memory.
  //   ST_FINISH   The job is done. Waits for the last writes to be
  //               acknowledged before going back to ST_IDLE.
  //
  //   RQ_LOAD_P   Reads the {multiplier, shift, bias} table into a small RAM.
  //   RQ_LOAD_ACC Reads a chunk of the GEMM result into the tile RAM.
  //   RQ_LOAD_X   Only if CTRL.add is set. Reads a residual chunk to add.
  //   RQ_OUT      Scales the result and streams the int16 output out.
  typedef enum logic [4:0] {
    ST_IDLE,
    ST_LOAD_A,
    ST_MAC,
    ST_MAC_TAIL,
    ST_DRAIN,
    ST_FINISH,
    RQ_LOAD_P,
    RQ_LOAD_ACC,
    RQ_LOAD_X,
    RQ_OUT,
    RQ_LOAD_L,     // lookup table -> LUT RAM (CTRL.lut_load)
    RQ_STATS,     // output row statistics -> S_ADDR (CTRL.ostats)
    ST_LERP,      // LERP job: the two tile rows, interpolated, out (CTRL.lerp)
    LN_LOAD_G,    // LayerNorm A: gamma -> LUT RAMs
    LN_LOAD_B,    // LayerNorm A: beta -> LUT RAMs
    LN_P1,        // LayerNorm A: zq in place, channel extremes, largest |y|
    LN_PAR,       // LayerNorm B: channel multipliers and biases
    LN_P2,        // LayerNorm B: the output, row by row
    RNG_LOAD_S,   // GEMM with rng_load: scales -> table S
    RNG_LOAD_B,   // ... biases -> table B
    RQ_DPAR,      // requant with dpar: parameters derived from the table
    HL_OUT,       // horizontal interpolation: the output pixels
    VA_OUT        // vector add: the output words
  } state_e;

  state_e state_q, state_d;  // state_q: current state (registered); state_d: next state

  // ---------------------------------------------------------------- bus side
  //
  // One registered request is presented on the A channel at a time. A new one
  // is loaded whenever the current one has been accepted (or none is pending),
  // which keeps a_valid/a_* stable as TL-UL requires. Writes win arbitration:
  // they are rare (NROWS words per weight row) and the read stream has the
  // reorder buffer to absorb the resulting bubble.

  tlul_pkg::tl_h2d_t areq_q;      // the one A-channel request currently presented on the bus
  logic              areq_valid_q; // areq_q's a_valid bit (kept separate so areq_q itself can hold still)
  logic              load_next;    // this cycle, replace areq_q with the next request to issue
  logic              req_accepted; // this cycle's request was accepted (a_valid & a_ready)

  // Drive the host (master) port from the one registered request, always
  // ready to accept a response since every issued request already has a
  // reserved reorder-buffer or write-credit slot waiting for it.
  always_comb begin
    tl_host_o          = areq_q;
    tl_host_o.a_valid  = areq_valid_q;
    tl_host_o.d_ready  = 1'b1;   // a slot is reserved for every request issued
  end

  // Read stream ------------------------------------------------------------
  //
  // Both streams (A tile, then W) are rows of rd_row_beats_q beats each; rows
  // start rd_stride_q bytes apart. With the stride equal to the row length
  // this is one contiguous run, which is the common case.
  logic [31:0]  rd_addr_q;       // address of the next read beat to issue
  logic [31:0]  rd_left_q;      // beats not yet requested, all rows
  logic [31:0]  rd_row_base_q;  // first address of the current row
  logic [31:0]  rd_row_beats_q; // beats per row
  logic [31:0]  rd_row_left_q;  // beats left in the current row
  logic [31:0]  rd_stride_q;    // bytes from one row start to the next
  logic         rd_can_issue;   // room in the reorder buffer for one more read, and reads are wanted

  logic [31:0]  rb_data_q [OUTSTANDING]; // reorder buffer: response data, one slot per outstanding read
  logic         rb_val_q  [OUTSTANDING]; // reorder buffer: slot holds an answered (not yet popped) beat
  logic [SW-1:0] rb_wr_q;       // slot a newly issued read will land in (advances on issue_rd)
  logic [SW-1:0] rb_rd_q;       // slot the consumer reads next (advances on rd_pop)
  logic [CW-1:0] rb_cnt_q;      // issued but not yet consumed

  logic         rd_valid;       // next beat, in order, is available
  logic [31:0]  rd_data;        // that beat's data
  logic         rd_pop;         // this cycle, the consumer takes rd_data and advances rb_rd_q

  assign rd_valid     = (rb_cnt_q != '0) & rb_val_q[rb_rd_q];
  assign rd_data      = rb_data_q[rb_rd_q];

  // Write stream -----------------------------------------------------------
  // Two producers (the GEMM drain and the requant output stage) share one
  // write path; only one is active in any given state, so a plain mux picks
  // between them.
  logic         wr_req;                 // the active producer has a word ready to write
  logic [31:0]  wr_addr, wr_data;       // that word's address and data
  logic         drain_wr_req, rq_wr_req;
  logic [31:0]  drain_wr_addr, drain_wr_data, rq_wr_addr, rq_wr_data;
  logic         os_wr_req;
  logic         lp_wr_req, lp_done;    // ST_LERP: a word to write, the last one issued
  logic [31:0]  lp_wr_addr, lp_wr_data;
  logic [31:0]  os_wr_addr, os_wr_data;   // RQ_STATS: one word per output row
  logic [11:0]    os_t_q, os_nw;         // RQ_STATS: word written, words owed
  logic           ms_ok_q;               // RQ_STATS with CTRL.msums: the word is read
  logic           os_busy;               // row sums still in their pipeline
  assign wr_req  = (state_q == RQ_OUT || state_q == LN_P2 || state_q == HL_OUT
                  || state_q == VA_OUT) ? rq_wr_req : (state_q == RQ_STATS) ? os_wr_req
                 : (state_q == ST_LERP) ? lp_wr_req : drain_wr_req;
  assign wr_addr = (state_q == RQ_OUT || state_q == LN_P2 || state_q == HL_OUT
                  || state_q == VA_OUT) ? rq_wr_addr : (state_q == RQ_STATS) ? os_wr_addr
                 : (state_q == ST_LERP) ? lp_wr_addr : drain_wr_addr;
  assign wr_data = (state_q == RQ_OUT || state_q == LN_P2 || state_q == HL_OUT
                  || state_q == VA_OUT) ? rq_wr_data : (state_q == RQ_STATS) ? os_wr_data
                 : (state_q == ST_LERP) ? lp_wr_data : drain_wr_data;
  logic [CW-1:0] wr_out_q;      // writes issued without an ack yet
  logic [SW-1:0] wr_src_q;      // a_source to tag the next write with (cycles through OUTSTANDING slots)

  logic sel_wr, sel_rd, issue_wr, issue_rd;
  // sel_wr/sel_rd: this cycle's arbitration winner (write beats read).
  // issue_wr/issue_rd: sel_* actually turned into a bus request this cycle.

  // Lost-response recovery. Every issued read remembers its address in its
  // reorder slot; when the head slot stays empty for RETRY_CYCLES after the
  // bus has gone silent, that one request is issued again. This works for
  // any MAX_INFLIGHT: with several in flight the later responses keep
  // arriving, the head stays empty, issue stops once the slots are full, and
  // the ensuing silence trips the timer.
  logic [31:0]   rb_addr_q [OUTSTANDING]; // reorder buffer: the address each outstanding read was sent to
  logic [31:0]   retry_addr;    // address to re-issue: the oldest outstanding read's
  logic [SW-1:0] retry_slot;    // its reorder-buffer slot (same as rb_rd_q)
  assign retry_addr = rb_addr_q[rb_rd_q];
  assign retry_slot = rb_rd_q;
  logic [31:0]   retry_cnt_q;      // cycles since the last sign of life (response, issue, or empty)
  logic          retry_pending_q;  // the oldest read has been silent for RETRY_CYCLES; re-issue it
  logic          sel_retry;        // this cycle's arbitration winner is the retry (highest priority)
  logic          issue_retry;      // the retry actually went out on the bus this cycle
  logic          retry_expired;    // retry_cnt_q has reached RETRY_CYCLES
  logic [31:0]   retry_n_q;   // retries performed, for diagnostics

  assign retry_expired = (RETRY_CYCLES != 0) & (retry_cnt_q == RETRY_CYCLES);
  assign sel_retry     = retry_pending_q;
  assign issue_retry   = load_next & sel_retry;

  assign rd_can_issue = (rd_left_q != 32'd0) & (rb_cnt_q != CW'(MAX_INFLIGHT))
                        & (STRICT_SERIAL ? (wr_out_q == '0) : 1'b1);

  // STRICT_SERIAL: never have a read and a write outstanding at the same
  // time. This exists because the DDR3 cache can drop a response if two
  // responses arrive close together. Keeping only one transaction in
  // flight avoids that case.
  assign sel_wr   = ~sel_retry & wr_req & (wr_out_q != CW'(MAX_INFLIGHT))
                           & (STRICT_SERIAL ? (rb_cnt_q == '0) : 1'b1);
  assign sel_rd   = ~sel_retry & ~sel_wr & rd_can_issue;
  // Load a new request only when one is actually being issued. The A
  // channel's address must stay fixed while a transaction is outstanding,
  // or the DDR3 cache can misbehave and evict the wrong line.
  assign req_accepted = areq_valid_q & tl_host_i.a_ready;
  assign load_next    = (~areq_valid_q | tl_host_i.a_ready)
                        & (sel_wr | sel_rd | sel_retry);

  assign issue_wr = load_next & sel_wr;
  assign issue_rd = load_next & sel_rd;

  // Responses --------------------------------------------------------------
  logic          rsp_rd;    // this cycle's D-channel response is read data
  logic          rsp_wr;    // this cycle's D-channel response is a write acknowledgement
  logic [SW-1:0] rsp_slot;  // which reorder-buffer/write-credit slot it answers (from d_source)

  assign rsp_rd   = tl_host_i.d_valid & (tl_host_i.d_opcode == tlul_pkg::AccessAckData);
  assign rsp_wr   = tl_host_i.d_valid & (tl_host_i.d_opcode == tlul_pkg::AccessAck);
  assign rsp_slot = tl_host_i.d_source[SW-1:0];

  // Registers and issues the next A-channel request (read, write or retry),
  // whichever arbitration picked; see load_next/sel_wr/sel_rd/sel_retry above.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      areq_q       <= '0;
      areq_valid_q <= 1'b0;
    end else begin
      // Accepted and nothing new to issue: drop a_valid but keep areq_q, so
      // the address stays put until the next real request.
      if (req_accepted) areq_valid_q <= 1'b0;

      if (load_next) begin
      areq_q <= '{
        a_opcode:  sel_wr ? tlul_pkg::PutFullData : tlul_pkg::Get,
        a_param:   3'h0,
        a_size:    top_pkg::TL_SZW'(2),   // 2^2 = 4 bytes
        a_source:  sel_wr    ? top_pkg::TL_AIW'({1'b1, wr_src_q})
                 : sel_retry ? top_pkg::TL_AIW'({1'b0, retry_slot})
                             : top_pkg::TL_AIW'({1'b0, rb_wr_q}),
        a_address: sel_wr    ? wr_addr
                 : sel_retry ? retry_addr
                             : rd_addr_q,
        a_mask:    4'hf,
        a_data:    sel_wr ? wr_data : 32'd0,
        a_user:    '0,
        a_valid:   1'b0,                  // driven separately
        d_ready:   1'b1
      };
      areq_valid_q <= 1'b1;
      end
    end
  end

  // Reorder buffer. A slot can never be re-issued before its response has been
  // consumed (rb_cnt_q gates issue), so the three writers below are mutually
  // exclusive per slot.
  for (genvar s = 0; s < int'(OUTSTANDING); s++) begin : gen_rb
    // Per-slot valid bit: set when that slot's response arrives, cleared
    // when a new read is issued into it or its data is consumed.
    always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
        rb_val_q[s] <= 1'b0;
      end else if (issue_rd && (rb_wr_q == SW'(s))) begin
        rb_val_q[s] <= 1'b0;
      end else if (rsp_rd && (rsp_slot == SW'(s))) begin
        rb_val_q[s] <= 1'b1;
      end else if (rd_pop && (rb_rd_q == SW'(s))) begin
        rb_val_q[s] <= 1'b0;
      end
    end
    // Per-slot payload: the response data, and the address it was for
    // (needed only for a retry).
    always_ff @(posedge clk_i) begin
      if (rsp_rd && (rsp_slot == SW'(s))) rb_data_q[s] <= tl_host_i.d_data;
      if (issue_rd && (rb_wr_q == SW'(s))) rb_addr_q[s] <= rd_addr_q;
    end
  end

  `include "student_gemm_core.svh"

  `include "student_gemm_gather.svh"

  `include "student_gemm_requant.svh"

  `include "student_gemm_layernorm.svh"

  `include "student_gemm_range.svh"

  `include "student_gemm_interp.svh"

  `include "student_gemm_vadd.svh"

  // Diagnostics: per-job bus counters, for debugging a stalled or wrong
  // job. wr_issue_cnt_q and wr_ack_cnt_q count writes issued and
  // acknowledged. Software can compare them against n_rows * m_len, the
  // number of writes a job owes, to check whether the block issued every
  // write it should have.
  logic [31:0] acc_cnt_q;  // A-channel requests accepted this job (reads + writes + retries)
  logic [31:0] rsp_cnt_q;  // D-channel responses seen this job (reads + write acks)
  logic [15:0] wr_issue_cnt_q;  // writes issued this job
  logic [15:0] wr_ack_cnt_q;    // write acks received this job
  // All four reset to 0 at the start of every job, so they read out as
  // "this job's" counts rather than a running total.
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      acc_cnt_q      <= '0;
      rsp_cnt_q      <= '0;
      wr_issue_cnt_q <= '0;
      wr_ack_cnt_q   <= '0;
    end else if (start_strobe) begin
      acc_cnt_q      <= '0;
      rsp_cnt_q      <= '0;
      wr_issue_cnt_q <= '0;
      wr_ack_cnt_q   <= '0;
    end else begin
      if (areq_valid_q & tl_host_i.a_ready) acc_cnt_q <= acc_cnt_q + 32'd1;
      if (tl_host_i.d_valid)                rsp_cnt_q <= rsp_cnt_q + 32'd1;
      if (issue_wr)                         wr_issue_cnt_q <= wr_issue_cnt_q + 16'd1;
      if (rsp_wr)                           wr_ack_cnt_q   <= wr_ack_cnt_q + 16'd1;
    end
  end

  // DBG: a live snapshot of what the FSM is doing/waiting on right now.
  assign hw2reg.dbg.d  = {rd_left_q[15:0], err_q, tl_host_i.d_valid,
                          tl_host_i.a_ready, areq_valid_q,
                          4'(wr_out_q), 4'(rb_cnt_q), 4'(state_q)};
  // DBG2: writes {issued, acked} for the job just finished.
  assign hw2reg.dbg2.d = {wr_issue_cnt_q, wr_ack_cnt_q};
  // DBG3: A-channel requests accepted this job.
  assign hw2reg.dbg3.d = acc_cnt_q;
  // DBG4: {retries performed (all-time), D-channel responses this job}.
  assign hw2reg.dbg4.d = {retry_n_q[15:0], rsp_cnt_q[15:0]};
  assign hw2reg.rq_amax.d = rq_amax_q;

`ifndef SYNTHESIS
  // Simulation-only stall watchdog. If the block is busy but nothing has
  // moved for a long time, dump what it is waiting on.
  logic [OUTSTANDING-1:0] rb_val_packed;  // rb_val_q as one vector, for a single %b in $display
  always_comb for (int i = 0; i < int'(OUTSTANDING); i++) rb_val_packed[i] = rb_val_q[i];

  int stall_cnt;  // cycles since anything last moved; dumps state once it crosses the threshold
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      stall_cnt <= 0;
    end else if (state_q == ST_IDLE || issue_rd || issue_wr || rsp_rd || rsp_wr || adv
                 || ln_issue || ly_busy || par_busy || rng_busy || state_q == RQ_DPAR
                 || state_q == HL_OUT || state_q == VA_OUT) begin
      stall_cnt <= 0;
    end else begin
      stall_cnt <= stall_cnt + 1;
      if (stall_cnt == 3000) begin
        $display("student_gemm STALL @%0t state=%0d m=%0d t=%0d kcnt=%0d n_rows=%0d",
                 $time, state_q, m_q, t_q, kcnt_q, n_rows_q);
        $display("  rd_left=%0d rb_cnt=%0d rb_wr=%0d rb_rd=%0d rb_val=%b wr_out=%0d",
                 rd_left_q, rb_cnt_q, rb_wr_q, rb_rd_q, rb_val_packed, wr_out_q);
        $display("  rd_valid=%b wbuf_val=%b areq_valid=%b a_ready=%b d_valid=%b",
                 rd_valid, wbuf_val_q, areq_valid_q, tl_host_i.a_ready, tl_host_i.d_valid);
        $display("  sel_wr=%b sel_rd=%b rd_can_issue=%b wr_req=%b pipe_idle=%b",
                 sel_wr, sel_rd, rd_can_issue, wr_req, pipe_idle);
      end
    end
  end

  // Simulation-only. The TL-UL sockets push the whole request struct through a
  // prim_fifo_sync whose DataKnown_A assertion fails on any X, but by then the
  // offending field is no longer identifiable. Catch it at the source.
  logic x_seen_a, x_seen_d;  // latch so each channel reports its first X only once
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      x_seen_a <= 1'b0;
      x_seen_d <= 1'b0;
    end else begin
      if (!x_seen_d && tl_host_i.d_valid &&
          $isunknown({tl_host_i.d_opcode, tl_host_i.d_size, tl_host_i.d_source,
                      tl_host_i.d_data, tl_host_i.d_error})) begin
        x_seen_d <= 1'b1;
        $display("student_gemm: X on D channel @%0t state=%0d opcode=%b size=%b source=%b error=%b data=%h",
                 $time, state_q, tl_host_i.d_opcode, tl_host_i.d_size,
                 tl_host_i.d_source, tl_host_i.d_error, tl_host_i.d_data);
      end
      if (!x_seen_a && tl_host_o.a_valid &&
          $isunknown({tl_host_o.a_opcode, tl_host_o.a_param, tl_host_o.a_size,
                      tl_host_o.a_source, tl_host_o.a_address, tl_host_o.a_mask,
                      tl_host_o.a_data, tl_host_o.a_user})) begin
        x_seen_a <= 1'b1;
        $display("student_gemm: X on A channel @%0t state=%0d opcode=%b size=%b source=%b addr=%h mask=%b data=%h",
                 $time, state_q, tl_host_o.a_opcode, tl_host_o.a_size,
                 tl_host_o.a_source, tl_host_o.a_address, tl_host_o.a_mask,
                 tl_host_o.a_data);
      end
    end
  end
`endif

endmodule
