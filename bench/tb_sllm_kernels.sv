`timescale 1ps/1ps
// Vivado 2025.2 Xsim bit-exact verification & cycle-accurate throughput testbench
// for all three pure-Siderix SLLM PL operators @ 300.0 MHz:
//   - `DUT_GEMV_512`: sllm_gemv_512 (512-bit W4-g128, 256 MACs/CC, B=1..8 PROJ/ARGMAX/TOPK64)
//   - `DUT_VEC_NORM`: sllm_vec_norm (RMSNorm D<=4096, SwiGLU, GeGLU, AllReduce/ResAdd, PostScale)
//   - `DUT_GQA_ROPE`: sllm_gqa_rope (hd=128/256/512, p-RoPE, v_norm, k_eq_v, kv_shared, i16-acc)

`ifdef DUT_GEMV_512
module tb_sllm_kernels #(
    parameter integer CLK_HALF_PS = 1667, // 300 MHz
    parameter string  VEC_PATH    = "build/vectors/vec_gemv_512.txt"
);
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #CLK_HALF_PS clk = ~clk;

    longint cc = 0;
    always @(posedge clk) cc <= cc + 1;

    reg          cmd_v = 1'b0; wire cmd_r; reg [63:0]  cmd_d = 64'd0;
    reg          act_v = 1'b0; wire act_r; reg [63:0]  act_d = 64'd0;
    reg          wl_v  = 1'b0; wire wl_r;  reg [255:0] wl_d  = 256'd0;
    reg          wh_v  = 1'b0; wire wh_r;  reg [255:0] wh_d  = 256'd0;
    reg          sc_v  = 1'b0; wire sc_r;  reg [63:0]  sc_d  = 64'd0;
    wire         out_v; reg out_r = 1'b1; wire out_l; wire [63:0] out_d;

    sllm_gemv_512 u_dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(cmd_d),     .s_axis_cmd_tvalid(cmd_v),     .s_axis_cmd_tready(cmd_r),
        .s_axis_act_tdata(act_d),     .s_axis_act_tvalid(act_v),     .s_axis_act_tready(act_r),
        .s_axis_w_lo_tdata(wl_d),     .s_axis_w_lo_tvalid(wl_v),     .s_axis_w_lo_tready(wl_r),
        .s_axis_w_hi_tdata(wh_d),     .s_axis_w_hi_tvalid(wh_v),     .s_axis_w_hi_tready(wh_r),
        .s_axis_scale_tdata(sc_d),    .s_axis_scale_tvalid(sc_v),    .s_axis_scale_tready(sc_r),
        .m_axis_out_tdata(out_d),     .m_axis_out_tvalid(out_v),     .m_axis_out_tready(out_r),
        .m_axis_out_tlast(out_l)
    );

    reg [63:0]  cmds    [0:15];
    reg [63:0]  act_mem [0:32767];
    reg [255:0] wl_mem  [0:16383];
    reg [255:0] wh_mem  [0:16383];
    reg [63:0]  sc_mem  [0:16383];
    reg [63:0]  exp_mem [0:4095];

    integer total_mm = 0;

    initial begin
        integer fd, rc, ncases, c, i, b, n_cmds;
        string kw, cname;
        integer n_batch, n_act_tot, n_act_slot, n_ws, n_exp;
        integer tx_a, tx_wl, tx_wh, tx_s, rx_o, mm;
        longint t_run0, t_run1;
        real cc_per_beat;

        rst_n = 1'b0;
        repeat (16) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        fd = $fopen(VEC_PATH, "r");
        if (fd == 0) $fatal(1, "Cannot open %s", VEC_PATH);
        rc = $fscanf(fd, "%d", ncases);
        if (rc != 1) $fatal(1, "Bad header in %s", VEC_PATH);

        for (c = 0; c < ncases; c++) begin
            rc = $fscanf(fd, "%s %s %d %d %d %d", kw, cname, n_batch, n_act_tot, n_ws, n_exp);
            if (rc != 6 || kw != "CASE") $fatal(1, "Bad CASE line %0d", c);
            rc = $fscanf(fd, "%d", n_cmds);
            for (i = 0; i < n_cmds; i++)    rc = $fscanf(fd, "%h", cmds[i]);
            for (i = 0; i < n_act_tot; i++) rc = $fscanf(fd, "%h", act_mem[i]);
            for (i = 0; i < n_ws; i++)      rc = $fscanf(fd, "%h %h %h", wl_mem[i], wh_mem[i], sc_mem[i]);
            for (i = 0; i < n_exp; i++)     rc = $fscanf(fd, "%h", exp_mem[i]);

            n_act_slot = n_act_tot / n_batch;
            for (b = 0; b < n_batch; b++) begin
                cmd_d <= cmds[b]; cmd_v <= 1'b1;
                @(posedge clk);
                while (!cmd_r) @(posedge clk);
                cmd_v <= 1'b0;

                tx_a = 0;
                while (tx_a < n_act_slot) begin
                    act_d <= act_mem[b * n_act_slot + tx_a]; act_v <= 1'b1;
                    @(posedge clk);
                    if (act_v && act_r) tx_a++;
                end
                act_v <= 1'b0;
            end

            cmd_d <= cmds[n_batch]; cmd_v <= 1'b1;
            @(posedge clk);
            while (!cmd_r) @(posedge clk);
            cmd_v <= 1'b0;
            t_run0 = cc;

            tx_wl = 0; tx_wh = 0; tx_s = 0; rx_o = 0; mm = 0;
            while (rx_o < n_exp) begin
                if (tx_wl < n_ws) begin wl_d <= wl_mem[tx_wl]; wl_v <= 1'b1; end else wl_v <= 1'b0;
                if (tx_wh < n_ws) begin wh_d <= wh_mem[tx_wh]; wh_v <= 1'b1; end else wh_v <= 1'b0;
                if (tx_s  < n_ws) begin sc_d <= sc_mem[tx_s];  sc_v <= 1'b1; end else sc_v <= 1'b0;
                @(posedge clk);
                if (wl_v && wl_r) tx_wl++;
                if (wh_v && wh_r) tx_wh++;
                if (sc_v && sc_r) tx_s++;
                if (out_v && out_r) begin
                    if (out_d !== exp_mem[rx_o]) begin
                        if (mm < 4) $display("  MISMATCH %s[%0d]: got=%h exp=%h", cname, rx_o, out_d, exp_mem[rx_o]);
                        mm++;
                    end
                    if (out_l !== (rx_o == n_exp - 1)) begin
                        if (mm < 4) $display("  TLAST MISMATCH %s[%0d]: got=%b exp=%b", cname, rx_o, out_l, rx_o == n_exp - 1);
                        mm++;
                    end
                    rx_o++;
                end
            end
            wl_v <= 1'b0; wh_v <= 1'b0; sc_v <= 1'b0;
            t_run1 = cc;
            repeat (4) @(posedge clk);

            total_mm += mm;
            cc_per_beat = (t_run1 - t_run0) * 1.0 / n_ws;
            $display("XSIM_GEMV_512 case=%-24s B=%0d beats=%0d out=%0d run_cc=%0d cc_per_512b=%.3f mm=%0d",
                     cname, n_batch, n_ws, n_exp, (t_run1 - t_run0), cc_per_beat, mm);
        end
        $fclose(fd);
        if (total_mm == 0)
            $display("PASS sllm_gemv_512 XSIM (%0d cases, 0 mismatches)", ncases);
        else
            $fatal(1, "FAIL sllm_gemv_512 XSIM: %0d mismatches", total_mm);
        $finish;
    end
endmodule

`elsif DUT_VEC_NORM
module tb_sllm_kernels #(
    parameter integer CLK_HALF_PS = 1667,
    parameter string  VEC_PATH    = "build/vectors/vec_vec_norm.txt"
);
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #CLK_HALF_PS clk = ~clk;

    longint cc = 0;
    always @(posedge clk) cc <= cc + 1;

    reg        cmd_v = 1'b0; wire cmd_r; reg [63:0] cmd_d = 64'd0;
    reg        a_v   = 1'b0; wire a_r;   reg [63:0] a_d   = 64'd0;
    reg        b_v   = 1'b0; wire b_r;   reg [63:0] b_d   = 64'd0;
    wire       out_v; reg out_r = 1'b1; wire out_l; wire [63:0] out_d;

    sllm_vec_norm u_dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(cmd_d), .s_axis_cmd_tvalid(cmd_v), .s_axis_cmd_tready(cmd_r),
        .s_axis_a_tdata(a_d),     .s_axis_a_tvalid(a_v),     .s_axis_a_tready(a_r),
        .s_axis_b_tdata(b_d),     .s_axis_b_tvalid(b_v),     .s_axis_b_tready(b_r),
        .m_axis_out_tdata(out_d), .m_axis_out_tvalid(out_v), .m_axis_out_tready(out_r),
        .m_axis_out_tlast(out_l)
    );

    reg [63:0] a_mem   [0:4095];
    reg [63:0] b_mem   [0:4095];
    reg [63:0] exp_mem [0:4095];
    integer total_mm = 0;

    initial begin
        integer fd, rc, ncases, c, i;
        string kw, cname;
        reg [63:0] cmd_val;
        integer na, nb, nexp, txa, txb, rxo, mm;
        longint t0, t1;

        rst_n = 1'b0;
        repeat (16) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        fd = $fopen(VEC_PATH, "r");
        if (fd == 0) $fatal(1, "Cannot open %s", VEC_PATH);
        rc = $fscanf(fd, "%d", ncases);

        for (c = 0; c < ncases; c++) begin
            rc = $fscanf(fd, "%s %s %d %d %d", kw, cname, na, nb, nexp);
            if (rc != 5 || kw != "CASE") $fatal(1, "Bad CASE %0d", c);
            rc = $fscanf(fd, "%h", cmd_val);
            for (i = 0; i < na;   i++) rc = $fscanf(fd, "%h", a_mem[i]);
            for (i = 0; i < nb;   i++) rc = $fscanf(fd, "%h", b_mem[i]);
            for (i = 0; i < nexp; i++) rc = $fscanf(fd, "%h", exp_mem[i]);

            cmd_d <= cmd_val; cmd_v <= 1'b1;
            @(posedge clk);
            while (!cmd_r) @(posedge clk);
            cmd_v <= 1'b0;
            t0 = cc;

            txa = 0; txb = 0; rxo = 0; mm = 0;
            while (rxo < nexp) begin
                if (txa < na) begin a_d <= a_mem[txa]; a_v <= 1'b1; end else a_v <= 1'b0;
                if (txb < nb) begin b_d <= b_mem[txb]; b_v <= 1'b1; end else b_v <= 1'b0;
                @(posedge clk);
                if (a_v && a_r) txa++;
                if (b_v && b_r) txb++;
                if (out_v && out_r) begin
                    if (out_d !== exp_mem[rxo]) begin
                        if (mm < 4) $display("  MISMATCH %s[%0d]: got=%h exp=%h", cname, rxo, out_d, exp_mem[rxo]);
                        mm++;
                    end
                    if (out_l !== (rxo == nexp - 1)) begin
                        if (mm < 4) $display("  TLAST MISMATCH %s[%0d]", cname, rxo);
                        mm++;
                    end
                    rxo++;
                end
            end
            a_v <= 1'b0; b_v <= 1'b0;
            t1 = cc;
            repeat (4) @(posedge clk);

            total_mm += mm;
            $display("XSIM_VEC_NORM case=%-28s beats=%0d run_cc=%0d cc_per_beat=%.3f mm=%0d",
                     cname, nexp, (t1 - t0), (t1 - t0) * 1.0 / nexp, mm);
        end
        $fclose(fd);
        if (total_mm == 0)
            $display("PASS sllm_vec_norm XSIM (%0d cases, 0 mismatches)", ncases);
        else
            $fatal(1, "FAIL sllm_vec_norm XSIM: %0d mismatches", total_mm);
        $finish;
    end
endmodule

`elsif DUT_GQA_ROPE
module tb_sllm_kernels #(
    parameter integer CLK_HALF_PS = 1667,
    parameter string  VEC_PATH    = "build/vectors/vec_gqa_rope.txt"
);
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #CLK_HALF_PS clk = ~clk;

    longint cc = 0;
    always @(posedge clk) cc <= cc + 1;

    reg        cmd_v = 1'b0; wire cmd_r; reg [63:0] cmd_d = 64'd0;
    reg        qkv_v = 1'b0; wire qkv_r; reg [63:0] qkv_d = 64'd0;
    reg        kv_v  = 1'b0; wire kv_r;  reg [63:0] kv_d  = 64'd0;
    reg        sc_v  = 1'b0; wire sc_r;  reg [31:0] sc_d  = 32'd0;
    wire       app_v; reg app_r = 1'b1; wire app_l; wire [63:0] app_d;
    wire       asc_v; reg asc_r = 1'b1; wire [31:0] asc_d;
    wire       out_v; reg out_r = 1'b1; wire out_l; wire [63:0] out_d;

    sllm_gqa_rope u_dut (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(cmd_d),              .s_axis_cmd_tvalid(cmd_v),              .s_axis_cmd_tready(cmd_r),
        .s_axis_qkv_tdata(qkv_d),              .s_axis_qkv_tvalid(qkv_v),              .s_axis_qkv_tready(qkv_r),
        .s_axis_kv_tdata(kv_d),                .s_axis_kv_tvalid(kv_v),                .s_axis_kv_tready(kv_r),
        .s_axis_kv_scale_tdata(sc_d),          .s_axis_kv_scale_tvalid(sc_v),          .s_axis_kv_scale_tready(sc_r),
        .m_axis_kv_append_tdata(app_d),        .m_axis_kv_append_tvalid(app_v),        .m_axis_kv_append_tready(app_r),
        .m_axis_kv_append_tlast(app_l),
        .m_axis_kv_append_scale_tdata(asc_d),  .m_axis_kv_append_scale_tvalid(asc_v),  .m_axis_kv_append_scale_tready(asc_r),
        .m_axis_out_tdata(out_d),              .m_axis_out_tvalid(out_v),              .m_axis_out_tready(out_r),
        .m_axis_out_tlast(out_l)
    );

    reg [63:0] qkv_mem [0:4095];
    reg [63:0] kv_mem  [0:32767];
    reg [31:0] sc_mem  [0:1023];
    reg [63:0] app_exp [0:1023];
    reg [31:0] asc_exp [0:3];
    reg [63:0] out_exp [0:1023];
    integer total_mm = 0;

    initial begin
        integer fd, rc, ncases, c, i;
        string kw, cname;
        reg [63:0] cmd_val;
        integer nqkv, nkv, nsc, napp, nasc, nout;
        integer txq, txk, txs, rxa, rxas, rxo, mm;
        longint t0, t1;

        rst_n = 1'b0;
        repeat (16) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        fd = $fopen(VEC_PATH, "r");
        if (fd == 0) $fatal(1, "Cannot open %s", VEC_PATH);
        rc = $fscanf(fd, "%d", ncases);

        for (c = 0; c < ncases; c++) begin
            rc = $fscanf(fd, "%s %s %d %d %d %d %d %d", kw, cname, nqkv, nkv, nsc, napp, nasc, nout);
            if (rc != 8 || kw != "CASE") $fatal(1, "Bad CASE %0d", c);
            rc = $fscanf(fd, "%h", cmd_val);
            for (i = 0; i < nqkv; i++) rc = $fscanf(fd, "%h", qkv_mem[i]);
            for (i = 0; i < nkv;  i++) rc = $fscanf(fd, "%h", kv_mem[i]);
            for (i = 0; i < nsc;  i++) rc = $fscanf(fd, "%h", sc_mem[i]);
            for (i = 0; i < napp; i++) rc = $fscanf(fd, "%h", app_exp[i]);
            for (i = 0; i < nasc; i++) rc = $fscanf(fd, "%h", asc_exp[i]);
            for (i = 0; i < nout; i++) rc = $fscanf(fd, "%h", out_exp[i]);

            cmd_d <= cmd_val; cmd_v <= 1'b1;
            @(posedge clk);
            while (!cmd_r) @(posedge clk);
            cmd_v <= 1'b0;
            t0 = cc;

            txq = 0; txk = 0; txs = 0; rxa = 0; rxas = 0; rxo = 0; mm = 0;
            while (rxo < nout || rxa < napp || rxas < nasc) begin
                if (txq < nqkv) begin qkv_d <= qkv_mem[txq]; qkv_v <= 1'b1; end else qkv_v <= 1'b0;
                if (txk < nkv)  begin kv_d  <= kv_mem[txk];  kv_v  <= 1'b1; end else kv_v  <= 1'b0;
                if (txs < nsc)  begin sc_d  <= sc_mem[txs];  sc_v  <= 1'b1; end else sc_v  <= 1'b0;
                @(posedge clk);
                if (qkv_v && qkv_r) txq++;
                if (kv_v  && kv_r)  txk++;
                if (sc_v  && sc_r)  txs++;
                if (app_v && app_r) begin
                    if (rxa >= napp || app_d !== app_exp[rxa]) begin
                        if (mm < 4) $display("  APP MISMATCH %s[%0d]: got=%h exp=%h", cname, rxa, app_d, app_exp[rxa]);
                        mm++;
                    end
                    rxa++;
                end
                if (asc_v && asc_r) begin
                    if (rxas >= nasc || asc_d !== asc_exp[rxas]) begin
                        if (mm < 4) $display("  ASC MISMATCH %s: got=%h exp=%h", cname, asc_d, asc_exp[0]);
                        mm++;
                    end
                    rxas++;
                end
                if (out_v && out_r) begin
                    if (out_d !== out_exp[rxo]) begin
                        if (mm < 4) $display("  OUT MISMATCH %s[%0d]: got=%h exp=%h", cname, rxo, out_d, out_exp[rxo]);
                        mm++;
                    end
                    if (out_l !== (rxo == nout - 1)) begin
                        if (mm < 4) $display("  TLAST MISMATCH %s[%0d]", cname, rxo);
                        mm++;
                    end
                    rxo++;
                end
            end
            qkv_v <= 1'b0; kv_v <= 1'b0; sc_v <= 1'b0;
            t1 = cc;
            repeat (4) @(posedge clk);

            total_mm += mm;
            $display("XSIM_GQA_ROPE case=%-28s out=%0d app=%0d run_cc=%0d mm=%0d",
                     cname, nout, napp, (t1 - t0), mm);
        end
        $fclose(fd);
        if (total_mm == 0)
            $display("PASS sllm_gqa_rope XSIM (%0d cases, 0 mismatches)", ncases);
        else
            $fatal(1, "FAIL sllm_gqa_rope XSIM: %0d mismatches", total_mm);
        $finish;
    end
endmodule
`endif
