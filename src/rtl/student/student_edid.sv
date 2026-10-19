// SPDX-License-Identifier: SHL-2.1
// SPDX-FileCopyrightText: 2024 RVLab Contributors
//
// EDID for the HDMI input: a read-only I2C slave at address 0x50.
//
// A video source reads the 128-byte EDID over the DDC lines before it sends
// any video. This EDID says: a DVI (not HDMI) display, one video mode,
// 1280x720 at 60 Hz (CEA-861 timing, 74.25 MHz). A DVI display gets plain
// RGB pixels with no audio packets. The bytes are below; the last byte is
// the checksum, so that all 128 bytes sum to zero.
//
// The bus runs at 100 kHz or less, against a 50 MHz clk_i. SCL and SDA are
// synchronised, and filtered so that a level counts only once it was seen
// in four samples in a row. The slave changes SDA only after SCL falls.
//
// Supported transfers: write the offset (one byte), and read any number of
// bytes from the offset, which wraps after 127.

module student_edid (
  input  logic clk_i,
  input  logic rst_ni,
  input  logic scl_i,
  input  logic sda_i,
  output logic sda_oe_o    // 1 pulls SDA low
);

  localparam logic [7:0] ROM [128] = '{
    8'h00, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'hFF, 8'h00,
    8'h4A, 8'hCC, 8'h01, 8'h00, 8'h01, 8'h00, 8'h00, 8'h00,
    8'h01, 8'h22, 8'h01, 8'h03, 8'h80, 8'h30, 8'h1B, 8'h78,
    8'h0A, 8'hEE, 8'h91, 8'hA3, 8'h54, 8'h4C, 8'h99, 8'h26,
    8'h0F, 8'h50, 8'h54, 8'h00, 8'h00, 8'h00, 8'h01, 8'h01,
    8'h01, 8'h01, 8'h01, 8'h01, 8'h01, 8'h01, 8'h01, 8'h01,
    8'h01, 8'h01, 8'h01, 8'h01, 8'h01, 8'h01, 8'h01, 8'h1D,
    8'h00, 8'h72, 8'h51, 8'hD0, 8'h1E, 8'h20, 8'h6E, 8'h28,
    8'h55, 8'h00, 8'hE0, 8'h0E, 8'h11, 8'h00, 8'h00, 8'h1E,
    8'h00, 8'h00, 8'h00, 8'hFD, 8'h00, 8'h32, 8'h4B, 8'h1E,
    8'h51, 8'h08, 8'h00, 8'h0A, 8'h20, 8'h20, 8'h20, 8'h20,
    8'h20, 8'h20, 8'h00, 8'h00, 8'h00, 8'hFC, 8'h00, 8'h52,
    8'h56, 8'h4C, 8'h41, 8'h42, 8'h20, 8'h44, 8'h45, 8'h50,
    8'h54, 8'h48, 8'h0A, 8'h20, 8'h00, 8'h00, 8'h00, 8'h10,
    8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00,
    8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h00, 8'h42
  };

  // ------------------------------------------------ sync and filter

  logic [1:0] scl_s, sda_s;
  logic [3:0] scl_h, sda_h;
  logic       scl_q, sda_q, scl_p, sda_p;

  always_ff @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      scl_s <= '1; sda_s <= '1;
      scl_h <= '1; sda_h <= '1;
      scl_q <= 1'b1; sda_q <= 1'b1;
      scl_p <= 1'b1; sda_p <= 1'b1;
    end else begin
      scl_s <= {scl_s[0], scl_i};
      sda_s <= {sda_s[0], sda_i};
      scl_h <= {scl_h[2:0], scl_s[1]};
      sda_h <= {sda_h[2:0], sda_s[1]};
      if (scl_h == 4'hF) scl_q <= 1'b1;
      if (scl_h == 4'h0) scl_q <= 1'b0;
      if (sda_h == 4'hF) sda_q <= 1'b1;
      if (sda_h == 4'h0) sda_q <= 1'b0;
      scl_p <= scl_q;
      sda_p <= sda_q;
    end
  end

  logic scl_rise, scl_fall, start, stop;
  assign scl_rise = scl_q & ~scl_p;
  assign scl_fall = ~scl_q & scl_p;
  assign start    = scl_q & scl_p & sda_p & ~sda_q;
  assign stop     = scl_q & scl_p & ~sda_p & sda_q;

  // ------------------------------------------------------ protocol

  typedef enum logic [2:0] {
    I_IDLE,
    I_ADDR,      // receiving the address byte
    I_ACK_ADDR,  // driving the ACK for it
    I_WR,        // receiving a data byte (the offset)
    I_ACK_WR,    // driving the ACK for it
    I_RD,        // sending a data byte
    I_RD_ACK     // the master's ACK or NACK
  } i2c_e;

  i2c_e       st_q;
  logic [3:0] bit_q;
  logic [7:0] sh_q;
  logic [6:0] offs_q;
  logic       rw_q;
  logic       nack_q;
  logic [7:0] byte_q;

  always_ff @(posedge clk_i, negedge rst_ni) begin
    if (!rst_ni) begin
      st_q     <= I_IDLE;
      bit_q    <= '0;
      sh_q     <= '0;
      offs_q   <= '0;
      rw_q     <= 1'b0;
      nack_q   <= 1'b0;
      byte_q   <= '0;
      sda_oe_o <= 1'b0;
    end else if (start) begin
      st_q     <= I_ADDR;
      bit_q    <= '0;
      sda_oe_o <= 1'b0;
    end else if (stop) begin
      st_q     <= I_IDLE;
      sda_oe_o <= 1'b0;
    end else begin
      unique case (st_q)
        I_ADDR, I_WR: begin
          if (scl_rise) begin
            sh_q  <= {sh_q[6:0], sda_q};
            bit_q <= bit_q + 1'b1;
          end
          if (scl_fall && bit_q == 4'd8) begin
            if (st_q == I_WR) begin
              offs_q   <= sh_q[6:0];
              sda_oe_o <= 1'b1;
              st_q     <= I_ACK_WR;
            end else if (sh_q[7:1] == 7'h50) begin
              rw_q     <= sh_q[0];
              sda_oe_o <= 1'b1;
              st_q     <= I_ACK_ADDR;
            end else begin
              st_q     <= I_IDLE;
            end
          end
        end
        I_ACK_ADDR: if (scl_fall) begin
          bit_q <= '0;
          if (rw_q) begin
            byte_q   <= ROM[offs_q];
            sda_oe_o <= ~ROM[offs_q][7];
            st_q     <= I_RD;
          end else begin
            sda_oe_o <= 1'b0;
            st_q     <= I_WR;
          end
        end
        I_ACK_WR: if (scl_fall) begin
          sda_oe_o <= 1'b0;
          bit_q    <= '0;
          st_q     <= I_WR;
        end
        I_RD: if (scl_fall) begin
          if (bit_q == 4'd7) begin
            sda_oe_o <= 1'b0;          // release SDA for the master's ACK
            offs_q   <= offs_q + 1'b1;
            st_q     <= I_RD_ACK;
          end else begin
            sda_oe_o <= ~byte_q[3'd6 - bit_q[2:0]];
            bit_q    <= bit_q + 1'b1;
          end
        end
        I_RD_ACK: begin
          if (scl_rise) nack_q <= sda_q;
          if (scl_fall) begin
            if (nack_q) begin
              st_q <= I_IDLE;
            end else begin
              byte_q   <= ROM[offs_q];
              sda_oe_o <= ~ROM[offs_q][7];
              bit_q    <= '0;
              st_q     <= I_RD;
            end
          end
        end
        default: sda_oe_o <= 1'b0;
      endcase
    end
  end

endmodule
