// SPDX-License-Identifier: SHL-2.1
// SPDX-FileCopyrightText: 2024 RVLab Contributors
//
// One TMDS input lane: a delay line, a 1:10 deserialiser, word alignment and
// the DVI 1.0 decoder.
//
// The data arrive at ten bits per pixel clock. Two ISERDESE2 in master/slave
// mode turn them into one 10-bit word per pixel clock. The word boundary and
// the sampling point are both unknown at power-up, so the lane searches for
// them:
//
//   1. For one word boundary (the ISERDES "bitslip" position), try each of
//      the 32 IDELAYE2 taps. A tap passes if, within MEAS_CYCLES pixel
//      clocks, at least MEAS_CYCLES/16 words are control tokens. Blanking
//      takes about a fifth of a 720p frame and sends only tokens, so a good
//      setting sees far more than that. A wrong boundary or a sampling point
//      on a bit edge sees almost none: no rotation of one token equals
//      another token.
//   2. If at least MIN_RUN taps in a row passed, set the tap to the middle
//      of the longest run and report locked. At 742.5 Mb/s one bit lasts
//      1347 ps and one tap is 78 ps, so 32 taps span more than one bit.
//   3. Otherwise apply one ISERDES bitslip and go back to 1. In DDR mode a
//      bitslip moves the boundary by 1 and 3 bits in turn; ten bitslips
//      visit all ten positions.
//
// When locked, the lane keeps counting tokens. If a whole window passes with
// fewer than the threshold, it drops the lock and searches again. This
// handles a cable that is unplugged and plugged in again.
//
// Decoded output, one word per pixel clock, two cycles after the ISERDES:
//   de_o = 0  the word was a control token, c_o holds its two bits
//   de_o = 1  the word was pixel data, d_o holds the decoded byte

module student_tmds_rx #(
  parameter int unsigned MEAS_CYCLES = 65536,   // power of two
  // Fewest passing taps in a row that count as an eye. A run that touches
  // tap 0 or tap 31 can be the cut-off part of an eye; its centre then has
  // little margin. Requiring a minimum width skips such runs; another
  // bitslip position then shows the whole eye.
  parameter int unsigned MIN_RUN     = 6
) (
  input  logic       clk_pix_i,
  input  logic       clk_ser_i,     // 5 x pixel clock, same source
  input  logic       rst_i,         // synchronous to clk_pix_i, active high
  input  logic       serial_i,      // from the IBUFDS in the top level

  output logic       locked_o,
  output logic [4:0] tap_o,
  output logic [3:0] slip_o,

  output logic       de_o,
  output logic [7:0] d_o,
  output logic [1:0] c_o
);

  localparam int unsigned MW = $clog2(MEAS_CYCLES);
  localparam logic [MW:0] THRESH = (MW+1)'(MEAS_CYCLES / 16);

  // ------------------------------------------------------- delay and SERDES

  logic       dly_ld;
  logic [4:0] tap_q;
  logic       delayed;
  logic       bitslip;
  logic       shift1, shift2;
  logic [7:0] qm;     // master Q1..Q8
  logic [1:0] qs;     // slave Q3, Q4

  (* IODELAY_GROUP = "HDMI-RX" *)   // same group as the IDELAYCTRL in student_hdmi
  IDELAYE2 #(
    .IDELAY_TYPE          ("VAR_LOAD"),
    .DELAY_SRC            ("IDATAIN"),
    .IDELAY_VALUE         (0),
    .HIGH_PERFORMANCE_MODE("TRUE"),
    .SIGNAL_PATTERN       ("DATA"),
    .REFCLK_FREQUENCY     (200.0),
    .CINVCTRL_SEL         ("FALSE"),
    .PIPE_SEL             ("FALSE")
  ) dly_i (
    .DATAOUT    (delayed),
    .CNTVALUEOUT(),
    .C          (clk_pix_i),
    .CE         (1'b0),
    .CINVCTRL   (1'b0),
    .CNTVALUEIN (tap_q),
    .DATAIN     (1'b0),
    .IDATAIN    (serial_i),
    .INC        (1'b0),
    .LD         (dly_ld),
    .LDPIPEEN   (1'b0),
    .REGRST     (1'b0)
  );

  ISERDESE2 #(
    .DATA_RATE        ("DDR"),
    .DATA_WIDTH       (10),
    .INTERFACE_TYPE   ("NETWORKING"),
    .IOBDELAY         ("IFD"),
    .NUM_CE           (1),
    .OFB_USED         ("FALSE"),
    .SERDES_MODE      ("MASTER"),
    .DYN_CLKDIV_INV_EN("FALSE"),
    .DYN_CLK_INV_EN   ("FALSE")
  ) des_master_i (
    .O           (),
    .Q1          (qm[0]),
    .Q2          (qm[1]),
    .Q3          (qm[2]),
    .Q4          (qm[3]),
    .Q5          (qm[4]),
    .Q6          (qm[5]),
    .Q7          (qm[6]),
    .Q8          (qm[7]),
    .SHIFTOUT1   (shift1),
    .SHIFTOUT2   (shift2),
    .BITSLIP     (bitslip),
    .CE1         (1'b1),
    .CE2         (1'b1),
    .CLKDIVP     (1'b0),
    .CLK         (clk_ser_i),
    .CLKB        (~clk_ser_i),
    .CLKDIV      (clk_pix_i),
    .OCLK        (1'b0),
    .OCLKB       (1'b0),
    .DYNCLKDIVSEL(1'b0),
    .DYNCLKSEL   (1'b0),
    .D           (1'b0),
    .DDLY        (delayed),
    .OFB         (1'b0),
    .RST         (rst_i),
    .SHIFTIN1    (1'b0),
    .SHIFTIN2    (1'b0)
  );

  ISERDESE2 #(
    .DATA_RATE        ("DDR"),
    .DATA_WIDTH       (10),
    .INTERFACE_TYPE   ("NETWORKING"),
    .IOBDELAY         ("IFD"),
    .NUM_CE           (1),
    .OFB_USED         ("FALSE"),
    .SERDES_MODE      ("SLAVE"),
    .DYN_CLKDIV_INV_EN("FALSE"),
    .DYN_CLK_INV_EN   ("FALSE")
  ) des_slave_i (
    .O           (),
    .Q1          (),
    .Q2          (),
    .Q3          (qs[0]),
    .Q4          (qs[1]),
    .Q5          (),
    .Q6          (),
    .Q7          (),
    .Q8          (),
    .SHIFTOUT1   (),
    .SHIFTOUT2   (),
    .BITSLIP     (bitslip),
    .CE1         (1'b1),
    .CE2         (1'b1),
    .CLKDIVP     (1'b0),
    .CLK         (clk_ser_i),
    .CLKB        (~clk_ser_i),
    .CLKDIV      (clk_pix_i),
    .OCLK        (1'b0),
    .OCLKB       (1'b0),
    .DYNCLKDIVSEL(1'b0),
    .DYNCLKSEL   (1'b0),
    .D           (1'b0),
    .DDLY        (1'b0),
    .OFB         (1'b0),
    .RST         (rst_i),
    .SHIFTIN1    (shift1),
    .SHIFTIN2    (shift2)
  );

  // The first bit received is on the highest Q output (slave Q4), and TMDS
  // sends bit 0 first.
  logic [9:0] word_q;
  always_ff @(posedge clk_pix_i) begin
    word_q <= {qm[0], qm[1], qm[2], qm[3], qm[4], qm[5], qm[6], qm[7], qs[0], qs[1]};
  end

  logic is_tok;
  assign is_tok = (word_q == 10'b1101010100) | (word_q == 10'b0010101011)
                | (word_q == 10'b0101010100) | (word_q == 10'b1010101011);

  // ------------------------------------------------------------- alignment

  typedef enum logic [2:0] {
    AL_LOAD,     // load tap_q into the delay line
    AL_SETTLE,   // let the new setting reach word_q
    AL_MEAS,     // count tokens for MEAS_CYCLES
    AL_PICK,     // all taps tried: choose one or slip
    AL_SLIP,     // move the word boundary by one bit
    AL_LOCKED
  } al_e;

  al_e         al_q;
  logic [MW:0] mcnt_q;      // window position
  logic [MW:0] tcnt_q;      // tokens seen in the window
  logic [3:0]  wait_q;
  logic [5:0]  run_q;       // passing taps in a row, ending at the last tap
  logic [5:0]  best_q;      // longest such run
  logic [4:0]  best_end_q;  // last tap of the longest run
  logic [3:0]  slip_q;
  logic        pass;
  logic        pick_ld_q;   // load the chosen tap, the cycle after AL_PICK

  assign pass    = (tcnt_q >= THRESH);
  assign dly_ld  = (al_q == AL_LOAD) | pick_ld_q;
  assign bitslip = (al_q == AL_SLIP) & (wait_q == 4'd0);

  always_ff @(posedge clk_pix_i) begin
    if (rst_i) begin
      al_q       <= AL_LOAD;
      tap_q      <= '0;
      mcnt_q     <= '0;
      tcnt_q     <= '0;
      wait_q     <= '0;
      run_q      <= '0;
      best_q     <= '0;
      best_end_q <= '0;
      slip_q     <= '0;
    end else begin
      unique case (al_q)
        AL_LOAD: begin
          wait_q <= '0;
          al_q   <= AL_SETTLE;
        end
        AL_SETTLE: begin
          wait_q <= wait_q + 1'b1;
          if (wait_q == 4'd15) begin
            mcnt_q <= '0;
            tcnt_q <= '0;
            al_q   <= AL_MEAS;
          end
        end
        AL_MEAS: begin
          mcnt_q <= mcnt_q + 1'b1;
          if (is_tok) tcnt_q <= tcnt_q + 1'b1;
          if (mcnt_q == (MW+1)'(MEAS_CYCLES - 1)) begin
            if (pass) begin
              run_q <= run_q + 1'b1;
              if (run_q + 1'b1 > best_q) begin
                best_q     <= run_q + 1'b1;
                best_end_q <= tap_q;
              end
            end else begin
              run_q <= '0;
            end
            if (tap_q == 5'd31) begin
              al_q <= AL_PICK;
            end else begin
              tap_q <= tap_q + 1'b1;
              al_q  <= AL_LOAD;
            end
          end
        end
        AL_PICK: begin
          run_q <= '0;
          if (best_q >= 6'(MIN_RUN)) begin
            tap_q <= best_end_q - 5'(best_q[5:1]);
            best_q <= '0;
            mcnt_q <= '0;
            tcnt_q <= '0;
            al_q   <= AL_LOCKED;
          end else begin
            tap_q  <= '0;
            best_q <= '0;
            wait_q <= '0;
            al_q   <= AL_SLIP;
          end
        end
        AL_SLIP: begin
          // One BITSLIP pulse, then wait for the ISERDES to apply it.
          wait_q <= wait_q + 1'b1;
          if (wait_q == 4'd0) slip_q <= (slip_q == 4'd9) ? 4'd0 : slip_q + 1'b1;
          if (wait_q == 4'd7) al_q <= AL_LOAD;
        end
        AL_LOCKED: begin
          mcnt_q <= mcnt_q + 1'b1;
          if (is_tok && !pass) tcnt_q <= tcnt_q + 1'b1;
          if (mcnt_q == (MW+1)'(MEAS_CYCLES - 1)) begin
            mcnt_q <= '0;
            tcnt_q <= '0;
            if (!pass) begin
              tap_q <= '0;
              al_q  <= AL_LOAD;
            end
          end
        end
        default: al_q <= AL_LOAD;
      endcase
    end
  end

  // AL_PICK sets tap_q to the chosen tap. The next cycle loads it.
  always_ff @(posedge clk_pix_i) pick_ld_q <= (al_q == AL_PICK) & (best_q >= 6'(MIN_RUN));

  assign locked_o = (al_q == AL_LOCKED) & ~pick_ld_q;
  assign tap_o    = tap_q;
  assign slip_o   = slip_q;

  // --------------------------------------------------------------- decoder

  logic [7:0] dd;
  assign dd = word_q[9] ? ~word_q[7:0] : word_q[7:0];

  always_ff @(posedge clk_pix_i) begin
    de_o <= ~is_tok;
    c_o  <= (word_q == 10'b1101010100) ? 2'b00 :
            (word_q == 10'b0010101011) ? 2'b01 :
            (word_q == 10'b0101010100) ? 2'b10 : 2'b11;
    d_o[0] <= dd[0];
    for (int i = 1; i < 8; i++)
      d_o[i] <= word_q[8] ? (dd[i] ^ dd[i-1]) : ~(dd[i] ^ dd[i-1]);
  end

endmodule
