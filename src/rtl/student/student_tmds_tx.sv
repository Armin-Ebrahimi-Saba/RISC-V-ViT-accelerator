// SPDX-License-Identifier: SHL-2.1
// SPDX-FileCopyrightText: 2024 RVLab Contributors
//
// One TMDS output lane: the DVI 1.0 8b/10b encoder and a 10:1 serialiser.
//
// The encoder follows the flow chart in the DVI 1.0 specification, section
// 3.3.3. In active video (de = 1) it turns 8 data bits into 10 and keeps the
// running DC balance (cnt_q). In blanking it sends one of four control
// tokens, chosen by {c1, c0}.
//
// With RAW = 1 the lane sends raw_i unchanged. The clock lane uses this to
// send 10'b0000011111, one pixel clock period per word.
//
// Two OSERDESE2 in master/slave mode make the 10:1 serialiser. clk_ser_i is
// five times clk_pix_i and both edges are used (DDR), so the lane runs at ten
// bits per pixel. Bit 0 goes out first.

module student_tmds_tx #(
  parameter bit RAW = 1'b0
) (
  input  logic       clk_pix_i,   // pixel clock
  input  logic       clk_ser_i,   // 5 x pixel clock, same source
  input  logic       rst_i,       // synchronous to clk_pix_i, active high

  input  logic       de_i,
  input  logic [7:0] d_i,
  input  logic [1:0] c_i,         // {c1, c0}, sent while de_i is low
  input  logic [9:0] raw_i,       // sent instead of the encoded word if RAW

  output logic       serial_o     // to the OBUFDS in the top level
);

  // ------------------------------------------------------------ encoder

  logic [3:0] n1d;
  logic [8:0] qm;
  logic [3:0] n1q;
  logic signed [4:0] cnt_q;
  logic [9:0] word_q;

  always_comb begin
    n1d = '0;
    for (int i = 0; i < 8; i++) n1d = n1d + 4'(d_i[i]);

    // Stage 1: XOR or XNOR chain, whichever gives fewer transitions.
    qm[0] = d_i[0];
    if ((n1d > 4'd4) || ((n1d == 4'd4) && !d_i[0])) begin
      for (int i = 1; i < 8; i++) qm[i] = ~(qm[i-1] ^ d_i[i]);
      qm[8] = 1'b0;
    end else begin
      for (int i = 1; i < 8; i++) qm[i] = qm[i-1] ^ d_i[i];
      qm[8] = 1'b1;
    end

    n1q = '0;
    for (int i = 0; i < 8; i++) n1q = n1q + 4'(qm[i]);
  end

  // Stage 2: DC balance. n1q - n0q = 2*n1q - 8.
  logic signed [4:0] diff;
  assign diff = signed'(5'({n1q, 1'b0} - 5'd8));

  always_ff @(posedge clk_pix_i) begin
    if (rst_i) begin
      cnt_q  <= '0;
      word_q <= 10'b1101010100;
    end else if (RAW) begin
      word_q <= raw_i;
    end else if (!de_i) begin
      cnt_q <= '0;
      unique case (c_i)
        2'b00: word_q <= 10'b1101010100;
        2'b01: word_q <= 10'b0010101011;
        2'b10: word_q <= 10'b0101010100;
        default: word_q <= 10'b1010101011;
      endcase
    end else if ((cnt_q == 0) || (n1q == 4'd4)) begin
      word_q <= {~qm[8], qm[8], qm[8] ? qm[7:0] : ~qm[7:0]};
      cnt_q  <= qm[8] ? cnt_q + diff : cnt_q - diff;
    end else if (((cnt_q > 0) && (n1q > 4'd4)) || ((cnt_q < 0) && (n1q < 4'd4))) begin
      word_q <= {1'b1, qm[8], ~qm[7:0]};
      cnt_q  <= cnt_q + (qm[8] ? 5'sd2 : 5'sd0) - diff;
    end else begin
      word_q <= {1'b0, qm[8], qm[7:0]};
      cnt_q  <= cnt_q - (qm[8] ? 5'sd0 : 5'sd2) + diff;
    end
  end

  // --------------------------------------------------------- serialiser

  logic shift1, shift2;

  OSERDESE2 #(
    .DATA_RATE_OQ  ("DDR"),
    .DATA_RATE_TQ  ("SDR"),
    .DATA_WIDTH    (10),
    .SERDES_MODE   ("MASTER"),
    .TRISTATE_WIDTH(1),
    .TBYTE_CTL     ("FALSE"),
    .TBYTE_SRC     ("FALSE")
  ) ser_master_i (
    .OQ       (serial_o),
    .OFB      (),
    .TQ       (),
    .TFB      (),
    .SHIFTOUT1(),
    .SHIFTOUT2(),
    .TBYTEOUT (),
    .CLK      (clk_ser_i),
    .CLKDIV   (clk_pix_i),
    .D1       (word_q[0]),
    .D2       (word_q[1]),
    .D3       (word_q[2]),
    .D4       (word_q[3]),
    .D5       (word_q[4]),
    .D6       (word_q[5]),
    .D7       (word_q[6]),
    .D8       (word_q[7]),
    .OCE      (1'b1),
    .RST      (rst_i),
    .SHIFTIN1 (shift1),
    .SHIFTIN2 (shift2),
    .T1       (1'b0),
    .T2       (1'b0),
    .T3       (1'b0),
    .T4       (1'b0),
    .TBYTEIN  (1'b0),
    .TCE      (1'b0)
  );

  OSERDESE2 #(
    .DATA_RATE_OQ  ("DDR"),
    .DATA_RATE_TQ  ("SDR"),
    .DATA_WIDTH    (10),
    .SERDES_MODE   ("SLAVE"),
    .TRISTATE_WIDTH(1),
    .TBYTE_CTL     ("FALSE"),
    .TBYTE_SRC     ("FALSE")
  ) ser_slave_i (
    .OQ       (),
    .OFB      (),
    .TQ       (),
    .TFB      (),
    .SHIFTOUT1(shift1),
    .SHIFTOUT2(shift2),
    .TBYTEOUT (),
    .CLK      (clk_ser_i),
    .CLKDIV   (clk_pix_i),
    .D1       (1'b0),
    .D2       (1'b0),
    .D3       (word_q[8]),
    .D4       (word_q[9]),
    .D5       (1'b0),
    .D6       (1'b0),
    .D7       (1'b0),
    .D8       (1'b0),
    .OCE      (1'b1),
    .RST      (rst_i),
    .SHIFTIN1 (1'b0),
    .SHIFTIN2 (1'b0),
    .T1       (1'b0),
    .T2       (1'b0),
    .T3       (1'b0),
    .T4       (1'b0),
    .TBYTEIN  (1'b0),
    .TCE      (1'b0)
  );

endmodule
