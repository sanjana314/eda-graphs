// Mapped netlist equivalent to tiny.def (pre-placement)
module helper (a, y);
  input a; output y;
  INV_X1 h0 (.A(a), .ZN(y));
endmodule

module tiny (in1, clk, out1, bus);
  input in1, clk;
  output out1;
  input [1:0] bus; /* unused bus to test expansion */
  wire n1, n2, n3;
  INV_X1 u1 ( .A(in1), .ZN(n1) );
  NAND2_X1 u2 ( .A1(in1), .A2(n1), .ZN(n2) );
  DFF_X1 u3 ( .D(n2), .CK(clk), .Q(n3) );
  INV_X1 u4 ( .A(n3), .ZN(out1) );
  SRAM_8x8 ram0 ( .ADDR(n3), .DOUT() );
endmodule
