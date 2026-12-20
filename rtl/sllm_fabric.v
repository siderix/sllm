`timescale 1ns / 1ps

// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (c) 2026 Wuqiong Zhao <wqzhao@ucsd.edu>
// ============================================================================
// sllm_fabric.v — Zero-DSP Dual-DDR4 Transport & Control Fabric ("SLL1")
// Target: AMD RealDigital RFSoC 4x2 (xczu48dr-ffvg1517-2-e)
//
// Zero neural compute, zero DSP48E2 slices:
//   1. 4x 32,768x64b zero-cascade URAM288 banks (32 URAM288 = 1 MiB, 2-cycle registered rd @ 300 MHz)
//   2. Hummingbird-grade PS DDR4 Column-Aligned 4x128b -> 512b Reader (40-bit DDR_LOW + DDR_HIGH):
//        - Configurable BTT (2^10..2^18 B, default 16 KiB), ARLEN (15/63/255), max_waves (1..4), ARQOS
//        - Independent 512-entry BRAM skew FIFOs per HP port (ZERO 4-way comb RVALID join!)
//        - Supports BOTH column-aligned striping (layout=0) AND GEM6 disjoint stripes (layout=1) for A/B sweep
//   3. Single Native 512-bit @ 300 MHz PL DDR4 MIG R/W Master (ROW_COLUMN_BANK, ARLEN=63, 4 KiB aligned)
//   4. 2x 33-beat 512-bit W4-g128 Super-Block Demuxers -> 2x sllm_gemv_512 (PS Core 0 + PL Core 1)
//   5. Shared sllm_vec_norm sequencer, sllm_ctl attention lane (sllm_gqa_rope) + 0-DSP 2-Core B=1..8 ARGMAX/TOPK64 reducer
//   6. Dedicated OP_BW_BENCH hardware microbenchmark + full AR/R/stall/cycle/checksum CSR telemetry
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Native UltraScale+ URAM288 Bank (32,768 x 64b = 8 parallel URAM288s, 2-cycle reg rd)
// ----------------------------------------------------------------------------
module sllm_uram_64 (
    input  wire        clk,
    input  wire        we,
    input  wire [14:0] wa,
    input  wire [63:0] wd,
    input  wire        re,
    input  wire [14:0] ra,
    output reg  [63:0] rd
);
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem0 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem1 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem2 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem3 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem4 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem5 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem6 [0:4095];
    (* ram_style = "ultra", rw_addr_collision = "no" *) reg [63:0] mem7 [0:4095];

    reg [63:0] rd0, rd1, rd2, rd3, rd4, rd5, rd6, rd7;
    reg [2:0]  ra_sel;
    reg        re_d1;

    always @(posedge clk) begin
        if (we && (wa[14:12] == 3'd0)) mem0[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd1)) mem1[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd2)) mem2[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd3)) mem3[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd4)) mem4[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd5)) mem5[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd6)) mem6[wa[11:0]] <= wd;
        if (we && (wa[14:12] == 3'd7)) mem7[wa[11:0]] <= wd;

        re_d1 <= re;
        if (re) begin
            ra_sel <= ra[14:12];
            if (ra[14:12] == 3'd0) rd0 <= mem0[ra[11:0]];
            if (ra[14:12] == 3'd1) rd1 <= mem1[ra[11:0]];
            if (ra[14:12] == 3'd2) rd2 <= mem2[ra[11:0]];
            if (ra[14:12] == 3'd3) rd3 <= mem3[ra[11:0]];
            if (ra[14:12] == 3'd4) rd4 <= mem4[ra[11:0]];
            if (ra[14:12] == 3'd5) rd5 <= mem5[ra[11:0]];
            if (ra[14:12] == 3'd6) rd6 <= mem6[ra[11:0]];
            if (ra[14:12] == 3'd7) rd7 <= mem7[ra[11:0]];
        end

        if (re_d1) begin
            case (ra_sel)
                3'd0: rd <= rd0;
                3'd1: rd <= rd1;
                3'd2: rd <= rd2;
                3'd3: rd <= rd3;
                3'd4: rd <= rd4;
                3'd5: rd <= rd5;
                3'd6: rd <= rd6;
                default: rd <= rd7;
            endcase
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 2. Backpressure-Safe 2-Cycle-RAM -> AXI-Stream Reader (8-Entry Skid FIFO)
// ----------------------------------------------------------------------------
module sllm_ram_reader (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [14:0] start_addr,
    input  wire [15:0] start_count,
    output wire        ram_re,
    output wire [14:0] ram_ra,
    input  wire [63:0] ram_rd,
    output wire [63:0] m_tdata,
    output wire        m_tvalid,
    input  wire        m_tready,
    output wire        active
);
    reg [14:0] cur_addr;
    reg [15:0] rem_reads;
    reg        pipe_v0, pipe_v1;
    reg [63:0] fifo [0:7];
    reg [2:0]  wptr, rptr;
    reg [3:0]  cnt;

    wire pop = (cnt != 4'd0) && m_tready;
    wire [3:0] inflight = cnt + {3'd0, pipe_v0} + {3'd0, pipe_v1};
    wire can_issue = (rem_reads != 16'd0) && (inflight < 4'd6);

    assign ram_re   = can_issue;
    assign ram_ra   = cur_addr;
    assign m_tvalid = (cnt != 4'd0);
    assign m_tdata  = fifo[rptr];
    assign active   = (rem_reads != 16'd0) || pipe_v0 || pipe_v1 || (cnt != 4'd0);

    always @(posedge clk) begin
        if (!rst_n) begin
            cur_addr  <= 15'd0;
            rem_reads <= 16'd0;
            pipe_v0   <= 1'b0;
            pipe_v1   <= 1'b0;
            wptr      <= 3'd0;
            rptr      <= 3'd0;
            cnt       <= 4'd0;
        end else if (start) begin
            cur_addr  <= start_addr;
            rem_reads <= start_count;
            pipe_v0   <= 1'b0;
            pipe_v1   <= 1'b0;
            wptr      <= 3'd0;
            rptr      <= 3'd0;
            cnt       <= 4'd0;
        end else begin
            pipe_v0 <= can_issue;
            pipe_v1 <= pipe_v0;
            if (can_issue) begin
                cur_addr  <= cur_addr + 15'd1;
                rem_reads <= rem_reads - 16'd1;
            end
            if (pipe_v1) begin
                fifo[wptr] <= ram_rd;
                wptr       <= wptr + 3'd1;
            end
            if (pop) begin
                rptr <= rptr + 3'd1;
            end
            case ({pipe_v1, pop})
                2'b10:   cnt <= cnt + 4'd1;
                2'b01:   cnt <= cnt - 4'd1;
                default: cnt <= cnt;
            endcase
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 3. Synchronous BRAM FWFT FIFO (Independent Per-Port Skew Buffer, 0 Comb RVALID Loop)
// ----------------------------------------------------------------------------
module sllm_bram_fifo #(
    parameter integer DATA_W = 128,
    parameter integer DEPTH_LOG2 = 9
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                flush,
    input  wire [DATA_W-1:0]   s_tdata,
    input  wire                s_tvalid,
    output wire                s_tready,
    output reg  [DATA_W-1:0]   m_tdata,
    output reg                 m_tvalid,
    input  wire                m_tready,
    output wire [DEPTH_LOG2:0] count
);
    localparam integer DEPTH = (1 << DEPTH_LOG2);
    (* ram_style = "block" *) reg [DATA_W-1:0] mem [0:DEPTH-1];

    reg [DEPTH_LOG2-1:0] wptr, rptr;
    reg [DEPTH_LOG2:0]   ram_cnt;
    reg                  pipe_v;
    reg [DATA_W-1:0]     pipe_d;

    wire [DEPTH_LOG2:0] total_cnt = ram_cnt + {{DEPTH_LOG2{1'b0}}, pipe_v}
                                            + {{DEPTH_LOG2{1'b0}}, m_tvalid};
    assign count    = total_cnt;
    assign s_tready = (ram_cnt < (DEPTH - 4));

    wire wr_en = s_tvalid && s_tready;
    wire out_can_take = !m_tvalid || m_tready;
    // The synchronous BRAM output holds its word while the output register stalls.
    // Refill an occupied read stage only on the edge that transfers its word.
    wire pipe_can_take = !pipe_v || out_can_take;
    wire rd_en = (ram_cnt != 0) && pipe_can_take;

    always @(posedge clk) begin
        if (!rst_n || flush) begin
            wptr     <= {DEPTH_LOG2{1'b0}};
            rptr     <= {DEPTH_LOG2{1'b0}};
            ram_cnt  <= {(DEPTH_LOG2+1){1'b0}};
            pipe_v   <= 1'b0;
            pipe_d   <= {DATA_W{1'b0}};
            m_tvalid <= 1'b0;
            m_tdata  <= {DATA_W{1'b0}};
        end else begin
            if (wr_en) begin
                mem[wptr] <= s_tdata;
                wptr      <= wptr + 1'b1;
            end
            if (rd_en) begin
                pipe_d <= mem[rptr];
                rptr   <= rptr + 1'b1;
            end
            if (pipe_can_take)
                pipe_v <= rd_en;

            case ({wr_en, rd_en})
                2'b10:   ram_cnt <= ram_cnt + 1'b1;
                2'b01:   ram_cnt <= ram_cnt - 1'b1;
                default: ram_cnt <= ram_cnt;
            endcase

            if (out_can_take) begin
                m_tvalid <= pipe_v;
                if (pipe_v)
                    m_tdata <= pipe_d;
            end
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 4. Pipelined AXI4 Read Master (40b/33b Addr, 128b/512b Data, 4 KiB Safe, Instrumented)
// ----------------------------------------------------------------------------
module sllm_axi_rd_master #(
    parameter integer ADDR_W     = 40,
    parameter integer DATA_W     = 128,
    parameter integer BEAT_SHIFT = 4  // 4 => 16 B (128b), 6 => 64 B (512b)
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                clear_err,

    // Command interface (accepts chained tiles back-to-back!)
    input  wire                cmd_valid,
    output wire                cmd_ready,
    input  wire [ADDR_W-1:0]   cmd_addr,
    input  wire [31:0]         cmd_bytes,

    // Runtime tuning CSRs
    input  wire [7:0]          cfg_arlen_m1,   // e.g. 15 or 63 or 255
    input  wire [4:0]          cfg_max_out,    // 1..16 outstanding AR bursts
    input  wire [3:0]          cfg_arqos,

    // AXI4 Read Master
    output wire [3:0]          m_axi_arid,
    output reg  [ADDR_W-1:0]   m_axi_araddr,
    output reg  [7:0]          m_axi_arlen,
    output wire [2:0]          m_axi_arsize,
    output wire [1:0]          m_axi_arburst,
    output wire                m_axi_arlock,
    output wire [3:0]          m_axi_arcache,
    output wire [2:0]          m_axi_arprot,
    output wire [3:0]          m_axi_arqos,
    output reg                 m_axi_arvalid,
    input  wire                m_axi_arready,

    input  wire [3:0]          m_axi_rid,
    input  wire [DATA_W-1:0]   m_axi_rdata,
    input  wire [1:0]          m_axi_rresp,
    input  wire                m_axi_rlast,
    input  wire                m_axi_rvalid,
    output wire                m_axi_rready,

    // Output stream -> independent per-port skew FIFO
    output wire [DATA_W-1:0]   m_tdata,
    output wire                m_tvalid,
    input  wire                m_tready,

    // Status & hardware telemetry
    output wire                busy,
    output wire                ar_fire_pulse,
    output wire                r_fire_pulse,
    output wire                r_stall_pulse,
    output reg                 err_sticky
);
    localparam integer MAX_4K_BEATS = (4096 >> BEAT_SHIFT); // 256 for 128b, 64 for 512b

    reg [ADDR_W-1:0] cur_addr;
    reg [27:0]       rem_beats;
    reg              pend_v;
    reg [ADDR_W-1:0] pend_addr;
    reg [27:0]       pend_beats;
    reg [5:0]        outstanding;
    reg [5:0]        eff_max_out_r;
    reg [8:0]        cap_beats_r;
    reg              busy_r;

    wire [8:0] max_cfg_beats = {1'b0, cfg_arlen_m1} + 9'd1;
    wire [8:0] cap_beats_w   = (max_cfg_beats > MAX_4K_BEATS[8:0]) ? MAX_4K_BEATS[8:0] : max_cfg_beats;

    // Beats remaining before crossing the next AXI 4 KiB boundary
    wire [11-BEAT_SHIFT:0] beat_in_4k = cur_addr[11:BEAT_SHIFT];
    wire [8:0] beats_to_4k = MAX_4K_BEATS[8:0] - {{(8-(11-BEAT_SHIFT)){1'b0}}, beat_in_4k};
    wire [8:0] lim_4k = (cap_beats_r < beats_to_4k) ? cap_beats_r : beats_to_4k;
    wire       rem_ge_512 = |rem_beats[27:9];
    wire [8:0] next_burst_beats = (!rem_ge_512 && (rem_beats[8:0] < lim_4k)) ? rem_beats[8:0] : lim_4k;

    wire ar_fire = m_axi_arvalid && m_axi_arready;
    wire r_fire  = m_axi_rvalid && m_axi_rready;
    wire r_last_fire = r_fire && m_axi_rlast;
    wire [5:0] next_out = outstanding + {5'd0, ar_fire} - {5'd0, r_last_fire};
    wire can_issue_ar = (!m_axi_arvalid || ar_fire) && (rem_beats != 28'd0) && (next_out < eff_max_out_r);

    assign m_axi_arid    = 4'd0;
    assign m_axi_arsize  = BEAT_SHIFT[2:0];
    assign m_axi_arburst = 2'b01; // INCR
    assign m_axi_arlock  = 1'b0;
    assign m_axi_arcache = 4'b0011; // Normal Non-cacheable Bufferable
    assign m_axi_arprot  = 3'b000;
    assign m_axi_arqos   = cfg_arqos;

    assign m_tdata       = m_axi_rdata;
    assign m_tvalid      = m_axi_rvalid;
    assign m_axi_rready  = m_tready;

    assign cmd_ready     = !pend_v;
    assign busy          = busy_r || (cmd_valid && cmd_ready);
    assign ar_fire_pulse = ar_fire;
    assign r_fire_pulse  = r_fire;
    assign r_stall_pulse = m_axi_rvalid && !m_tready;

    always @(posedge clk) begin
        if (!rst_n) begin
            cur_addr      <= {ADDR_W{1'b0}};
            rem_beats     <= 28'd0;
            pend_v        <= 1'b0;
            pend_addr     <= {ADDR_W{1'b0}};
            pend_beats    <= 28'd0;
            outstanding   <= 6'd0;
            eff_max_out_r <= 6'd8;
            cap_beats_r   <= MAX_4K_BEATS[8:0];
            busy_r        <= 1'b0;
            m_axi_araddr  <= {ADDR_W{1'b0}};
            m_axi_arlen   <= 8'd0;
            m_axi_arvalid <= 1'b0;
            err_sticky    <= 1'b0;
        end else begin
            eff_max_out_r <= (cfg_max_out == 5'd0) ? 6'd1 : {1'b0, cfg_max_out};
            cap_beats_r   <= cap_beats_w;
            busy_r        <= pend_v || (rem_beats != 28'd0) || m_axi_arvalid || (outstanding != 6'd0) || (cmd_valid && cmd_ready);
            if (clear_err) begin
                err_sticky <= 1'b0;
            end else if (r_fire && (m_axi_rresp != 2'b00)) begin
                err_sticky <= 1'b1;
            end

            outstanding <= next_out;

            // Back-to-back AR issuance (1 AR/cycle, zero inter-burst bubble!)
            if (can_issue_ar) begin
                m_axi_araddr  <= cur_addr;
                m_axi_arlen   <= next_burst_beats[7:0] - 8'd1;
                m_axi_arvalid <= 1'b1;
                cur_addr      <= cur_addr + {{(ADDR_W-9-BEAT_SHIFT){1'b0}}, next_burst_beats, {BEAT_SHIFT{1'b0}}};
                rem_beats     <= rem_beats - {19'd0, next_burst_beats};
            end else if (ar_fire) begin
                m_axi_arvalid <= 1'b0;
            end

            // 1-deep tile prefetch buffer (zero inter-tile barrier stall across HP0..HP3!)
            if (rem_beats == 28'd0) begin
                if (pend_v) begin
                    cur_addr  <= pend_addr;
                    rem_beats <= pend_beats;
                    pend_v    <= 1'b0;
                end else if (cmd_valid && cmd_ready) begin
                    cur_addr  <= cmd_addr;
                    rem_beats <= cmd_bytes[31:BEAT_SHIFT];
                end
            end else if (cmd_valid && cmd_ready) begin
                pend_v     <= 1'b1;
                pend_addr  <= cmd_addr;
                pend_beats <= cmd_bytes[31:BEAT_SHIFT];
            end
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 5. Simple AXI4 Write Master (KV cache append)
// ----------------------------------------------------------------------------
module sllm_axi_wr_master #(
    parameter integer ADDR_W     = 40,
    parameter integer DATA_W     = 128,
    parameter integer BEAT_SHIFT = 4
) (
    input  wire                clk,
    input  wire                rst_n,
    input  wire                clear_err,

    input  wire                start,
    input  wire [ADDR_W-1:0]   start_addr,
    input  wire [15:0]         start_beats,

    input  wire [DATA_W-1:0]   s_tdata,
    input  wire                s_tvalid,
    output wire                s_tready,

    output wire [3:0]          m_axi_awid,
    output reg  [ADDR_W-1:0]   m_axi_awaddr,
    output reg  [7:0]          m_axi_awlen,
    output wire [2:0]          m_axi_awsize,
    output wire [1:0]          m_axi_awburst,
    output wire                m_axi_awlock,
    output wire [3:0]          m_axi_awcache,
    output wire [2:0]          m_axi_awprot,
    output wire [3:0]          m_axi_awqos,
    output reg                 m_axi_awvalid,
    input  wire                m_axi_awready,

    output wire [DATA_W-1:0]   m_axi_wdata,
    output wire [DATA_W/8-1:0] m_axi_wstrb,
    output wire                m_axi_wlast,
    output wire                m_axi_wvalid,
    input  wire                m_axi_wready,

    input  wire [3:0]          m_axi_bid,
    input  wire [1:0]          m_axi_bresp,
    input  wire                m_axi_bvalid,
    output wire                m_axi_bready,

    output wire                busy,
    output reg                 err_sticky
);
    localparam integer MAX_4K_BEATS = (4096 >> BEAT_SHIFT);
    localparam [1:0] ST_IDLE = 2'd0, ST_AW = 2'd1, ST_W = 2'd2, ST_B = 2'd3;

    reg [1:0]        st;
    reg [ADDR_W-1:0] cur_addr;
    reg [15:0]       rem_beats;
    reg [8:0]        burst_rem;

    wire [11-BEAT_SHIFT:0] beat_in_4k = cur_addr[11:BEAT_SHIFT];
    wire [8:0] beats_to_4k = MAX_4K_BEATS[8:0] - {{(8-(11-BEAT_SHIFT)){1'b0}}, beat_in_4k};
    wire [8:0] lim_burst   = (beats_to_4k > 9'd64) ? 9'd64 : beats_to_4k;
    wire [8:0] next_beats  = (rem_beats < {7'd0, lim_burst}) ? rem_beats[8:0] : lim_burst;

    assign m_axi_awid    = 4'd0;
    assign m_axi_awsize  = BEAT_SHIFT[2:0];
    assign m_axi_awburst = 2'b01;
    assign m_axi_awlock  = 1'b0;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 3'b000;
    assign m_axi_awqos   = 4'd0;

    assign m_axi_wdata   = s_tdata;
    assign m_axi_wstrb   = {(DATA_W/8){1'b1}};
    assign m_axi_wlast   = (burst_rem == 9'd1);
    assign m_axi_wvalid  = (st == ST_W) && s_tvalid;
    assign s_tready      = (st == ST_W) && m_axi_wready;
    assign m_axi_bready  = (st == ST_B);
    assign busy          = (st != ST_IDLE);

    always @(posedge clk) begin
        if (!rst_n) begin
            st            <= ST_IDLE;
            cur_addr      <= {ADDR_W{1'b0}};
            rem_beats     <= 16'd0;
            burst_rem     <= 9'd0;
            m_axi_awaddr  <= {ADDR_W{1'b0}};
            m_axi_awlen   <= 8'd0;
            m_axi_awvalid <= 1'b0;
            err_sticky    <= 1'b0;
        end else begin
            if (clear_err) err_sticky <= 1'b0;
            else if (m_axi_bvalid && m_axi_bready && (m_axi_bresp != 2'b00)) err_sticky <= 1'b1;

            case (st)
                ST_IDLE: begin
                    if (start && (start_beats != 16'd0)) begin
                        cur_addr  <= start_addr;
                        rem_beats <= start_beats;
                        st        <= ST_AW;
                    end
                end
                ST_AW: begin
                    if (!m_axi_awvalid) begin
                        m_axi_awaddr  <= cur_addr;
                        m_axi_awlen   <= next_beats[7:0] - 8'd1;
                        m_axi_awvalid <= 1'b1;
                        burst_rem     <= next_beats;
                    end else if (m_axi_awready) begin
                        m_axi_awvalid <= 1'b0;
                        cur_addr      <= cur_addr + {{(ADDR_W-9-BEAT_SHIFT){1'b0}}, burst_rem, {BEAT_SHIFT{1'b0}}};
                        rem_beats     <= rem_beats - {7'd0, burst_rem};
                        st            <= ST_W;
                    end
                end
                ST_W: begin
                    if (s_tvalid && m_axi_wready) begin
                        if (burst_rem == 9'd1) st <= ST_B;
                        else burst_rem <= burst_rem - 9'd1;
                    end
                end
                ST_B: begin
                    if (m_axi_bvalid) begin
                        if (rem_beats != 16'd0) st <= ST_AW;
                        else st <= ST_IDLE;
                    end
                end
            endcase
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 6. Column-Aligned 4x128b -> 512b PS DDR4 Reader
//    - Independent 512-entry BRAM skew FIFOs per HP port (0 comb 4-way RVALID loop!)
//    - Programmable BTT (2^10..2^18 B), layout (0=Col-Aligned, 1=GEM6 Disjoint), ARLEN, QoS
//    - Synchronized double-buffered tile waves keep HP0..HP3 inside the same open DRAM row!
// ----------------------------------------------------------------------------
module sllm_ps_col_reader (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         clear_err,
    input  wire         start,
    input  wire [39:0]  start_addr,
    input  wire [31:0]  start_bytes,    // multiple of 64 bytes
    input  wire         layout_disjoint,// 0=Hummingbird col-aligned, 1=GEM6 4-way disjoint
    input  wire [4:0]   cfg_btt_log2,   // 10..18 (default 14 = 16 KiB)
    input  wire [7:0]   cfg_arlen_m1,   // default 15 (AFI 16-beat) or 63 or 255
    input  wire [4:0]   cfg_max_out,    // default 8
    input  wire [3:0]   cfg_arqos,

    // Sub-command interfaces to the 4 independent HP0..HP3 read masters
    output reg          c0_valid, input wire c0_ready, output reg [39:0] c0_addr, output reg [31:0] c0_bytes,
    output reg          c1_valid, input wire c1_ready, output reg [39:0] c1_addr, output reg [31:0] c1_bytes,
    output reg          c2_valid, input wire c2_ready, output reg [39:0] c2_addr, output reg [31:0] c2_bytes,
    output reg          c3_valid, input wire c3_ready, output reg [39:0] c3_addr, output reg [31:0] c3_bytes,
    input  wire         b0_busy,  input wire b1_busy,  input wire b2_busy,  input wire b3_busy,

    // Incoming 128-bit streams from the 4 HP0..HP3 read masters
    input  wire [127:0] s0_tdata, input wire s0_tvalid, output wire s0_tready,
    input  wire [127:0] s1_tdata, input wire s1_tvalid, output wire s1_tready,
    input  wire [127:0] s2_tdata, input wire s2_tvalid, output wire s2_tready,
    input  wire [127:0] s3_tdata, input wire s3_tvalid, output wire s3_tready,

    // Reassembled 512-bit stream (`{HP3, HP2, HP1, HP0}`)
    output wire [511:0] m_tdata,
    output wire         m_tvalid,
    input  wire         m_tready,
    output wire         busy
);
    // 4 independent 512-entry x 128b BRAM skew FIFOs (2 RAMB36 each = 8 RAMB36 total)
    wire [127:0] f0_d, f1_d, f2_d, f3_d;
    wire         f0_v, f1_v, f2_v, f3_v;
    wire [9:0]   f0_cnt, f1_cnt, f2_cnt, f3_cnt;
    wire         join_pop = f0_v && f1_v && f2_v && f3_v && m_tready;

    sllm_bram_fifo #(.DATA_W(128), .DEPTH_LOG2(9)) u_f0 (
        .clk(clk), .rst_n(rst_n), .flush(start),
        .s_tdata(s0_tdata), .s_tvalid(s0_tvalid), .s_tready(s0_tready),
        .m_tdata(f0_d), .m_tvalid(f0_v), .m_tready(join_pop), .count(f0_cnt)
    );
    sllm_bram_fifo #(.DATA_W(128), .DEPTH_LOG2(9)) u_f1 (
        .clk(clk), .rst_n(rst_n), .flush(start),
        .s_tdata(s1_tdata), .s_tvalid(s1_tvalid), .s_tready(s1_tready),
        .m_tdata(f1_d), .m_tvalid(f1_v), .m_tready(join_pop), .count(f1_cnt)
    );
    sllm_bram_fifo #(.DATA_W(128), .DEPTH_LOG2(9)) u_f2 (
        .clk(clk), .rst_n(rst_n), .flush(start),
        .s_tdata(s2_tdata), .s_tvalid(s2_tvalid), .s_tready(s2_tready),
        .m_tdata(f2_d), .m_tvalid(f2_v), .m_tready(join_pop), .count(f2_cnt)
    );
    sllm_bram_fifo #(.DATA_W(128), .DEPTH_LOG2(9)) u_f3 (
        .clk(clk), .rst_n(rst_n), .flush(start),
        .s_tdata(s3_tdata), .s_tvalid(s3_tvalid), .s_tready(s3_tready),
        .m_tdata(f3_d), .m_tvalid(f3_v), .m_tready(join_pop), .count(f3_cnt)
    );

    assign m_tdata  = {f3_d, f2_d, f1_d, f0_d};
    assign m_tvalid = f0_v && f1_v && f2_v && f3_v;

    // Synchronized wave scheduler across HP0..HP3
    reg [39:0] cur_tile_addr;
    reg [31:0] rem_bytes;
    reg        disjoint_r;

    wire [31:0] btt_bytes = (cfg_btt_log2 < 5'd10) ? 32'd1024 :
                            (cfg_btt_log2 > 5'd18) ? 32'd262144 :
                            (32'd1 << cfg_btt_log2);
    wire [31:0] tile_bytes = disjoint_r ? rem_bytes :
                             ((rem_bytes > btt_bytes) ? btt_bytes : rem_bytes);
    wire [31:0] sub_bytes  = {2'b00, tile_bytes[31:2]}; // exact tile_bytes / 4 (multiple of 16 B)

    wire all_cmd_idle = !c0_valid && !c1_valid && !c2_valid && !c3_valid;
    wire all_rd_ready = c0_ready && c1_ready && c2_ready && c3_ready;
    // Double-buffered wave pacing: allow issuing next tile as soon as all 4 masters accept previous ARs
    // AND no FIFO exceeds half full (prevents cross-port row drift while keeping pipeline 100% full!).
    wire fifos_room = (f0_cnt < 10'd320) && (f1_cnt < 10'd320) && (f2_cnt < 10'd320) && (f3_cnt < 10'd320);

    assign busy = (rem_bytes != 32'd0) || !all_cmd_idle ||
                  b0_busy || b1_busy || b2_busy || b3_busy ||
                  (f0_cnt != 10'd0) || (f1_cnt != 10'd0) || (f2_cnt != 10'd0) || (f3_cnt != 10'd0);

    always @(posedge clk) begin
        if (!rst_n) begin
            cur_tile_addr <= 40'd0;
            rem_bytes     <= 32'd0;
            disjoint_r    <= 1'b0;
            c0_valid <= 1'b0; c1_valid <= 1'b0; c2_valid <= 1'b0; c3_valid <= 1'b0;
            c0_addr  <= 40'd0; c1_addr <= 40'd0; c2_addr <= 40'd0; c3_addr <= 40'd0;
            c0_bytes <= 32'd0; c1_bytes <= 32'd0; c2_bytes <= 32'd0; c3_bytes <= 32'd0;
        end else begin
            if (c0_valid && c0_ready) c0_valid <= 1'b0;
            if (c1_valid && c1_ready) c1_valid <= 1'b0;
            if (c2_valid && c2_ready) c2_valid <= 1'b0;
            if (c3_valid && c3_ready) c3_valid <= 1'b0;

            if (start) begin
                cur_tile_addr <= start_addr;
                rem_bytes     <= start_bytes;
                disjoint_r    <= layout_disjoint;
                c0_valid <= 1'b0; c1_valid <= 1'b0; c2_valid <= 1'b0; c3_valid <= 1'b0;
            end else if ((rem_bytes != 32'd0) && all_cmd_idle && all_rd_ready && fifos_room) begin
                c0_addr  <= cur_tile_addr;
                c1_addr  <= cur_tile_addr + {8'd0, sub_bytes};
                c2_addr  <= cur_tile_addr + {7'd0, sub_bytes, 1'b0};
                c3_addr  <= cur_tile_addr + {8'd0, sub_bytes} + {7'd0, sub_bytes, 1'b0};
                c0_bytes <= sub_bytes;
                c1_bytes <= sub_bytes;
                c2_bytes <= sub_bytes;
                c3_bytes <= sub_bytes;
                c0_valid <= 1'b1;
                c1_valid <= 1'b1;
                c2_valid <= 1'b1;
                c3_valid <= 1'b1;
                cur_tile_addr <= cur_tile_addr + {8'd0, tile_bytes};
                rem_bytes     <= rem_bytes - tile_bytes;
            end
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 7. 512-bit W4-g128 33-Beat Super-Block Demux + Zero-DSP BRAM Row-Quad B-Replay (II=1!)
//    - Beat 0: captures 8 x 64b E6M10 scale quads; Beats 1..32: emits 512b weights + 64b scale
//    - B == 1: 100% direct bypass (0 extra latency)
//    - B in 2..8: Pass 0 streams & captures row-quad (<=512 chunks x 576b = 8 RAMB36, 0 DSP) at II=1;
//      Passes 1..B-1 pause DDR4 (`s_tready=0`, 0 extra reads!) and replay from BRAM at exact II=1!
// ----------------------------------------------------------------------------
module sllm_w4_demux_512 (
    input  wire         clk,
    input  wire         rst_n,
    input  wire         op_reset,
    input  wire         op_active,
    input  wire [9:0]   cfg_num_chunks, // 4..512 (num_groups * 4)
    input  wire [3:0]   cfg_eff_batch,  // 1..8
    input  wire [511:0] s_tdata,
    input  wire         s_tvalid,
    output wire         s_tready,
    output reg  [255:0] m_wl_tdata,
    output reg          m_wl_tvalid,
    input  wire         m_wl_tready,
    output reg  [255:0] m_wh_tdata,
    output reg          m_wh_tvalid,
    input  wire         m_wh_tready,
    output reg  [63:0]  m_sc_tdata,
    output reg          m_sc_tvalid,
    input  wire         m_sc_tready
);
    reg [5:0]   beat_idx; // 0..32
    reg [511:0] sc_buf;

    // 512 x 576b SDP BRAM row-quad replay buffer (8 RAMB36E2, 0 DSPs, cascade_height=1)
    (* ram_style = "block", cascade_height = 1 *) reg [575:0] rep_mem [0:511];
    reg [575:0] rep_rd_q;
    reg [3:0]   rep_pass;
    reg [9:0]   rep_cap_idx;
    reg [9:0]   rep_ra;
    reg [9:0]   rep_emit_cnt;
    reg         rep_pipe_v;

    wire in_replay   = (rep_pass != 4'd0);
    wire need_replay = (cfg_eff_batch > 4'd1);

    wire out_free = (!m_wl_tvalid || m_wl_tready) &&
                    (!m_wh_tvalid || m_wh_tready) &&
                    (!m_sc_tvalid || m_sc_tready);
    assign s_tready = op_active && !in_replay && ((beat_idx == 6'd0) || out_free);

    wire [5:0] w_idx = beat_idx - 6'd1; // 0..31
    wire [2:0] g_sel = w_idx[4:2];      // 0..7
    reg [63:0] cur_sc;
    always @(*) begin
        case (g_sel)
            3'd0: cur_sc = sc_buf[63:0];
            3'd1: cur_sc = sc_buf[127:64];
            3'd2: cur_sc = sc_buf[191:128];
            3'd3: cur_sc = sc_buf[255:192];
            3'd4: cur_sc = sc_buf[319:256];
            3'd5: cur_sc = sc_buf[383:320];
            3'd6: cur_sc = sc_buf[447:384];
            default: cur_sc = sc_buf[511:448];
        endcase
    end

    wire rep_wr_en = op_active && !in_replay && need_replay && s_tvalid && s_tready && (beat_idx != 6'd0);
    wire rep_rd_en = op_active &&  in_replay && (rep_ra < cfg_num_chunks) && (!rep_pipe_v || out_free);

    always @(posedge clk) begin
        if (rep_wr_en) rep_mem[rep_cap_idx[8:0]] <= {cur_sc, s_tdata};
        if (rep_rd_en) rep_rd_q <= rep_mem[rep_ra[8:0]];
    end

    always @(posedge clk) begin
        if (!rst_n || op_reset) begin
            beat_idx     <= 6'd0;
            sc_buf       <= 512'd0;
            rep_pass     <= 4'd0;
            rep_cap_idx  <= 10'd0;
            rep_ra       <= 10'd0;
            rep_emit_cnt <= 10'd0;
            rep_pipe_v   <= 1'b0;
            m_wl_tdata   <= 256'd0; m_wl_tvalid <= 1'b0;
            m_wh_tdata   <= 256'd0; m_wh_tvalid <= 1'b0;
            m_sc_tdata   <= 64'd0;  m_sc_tvalid <= 1'b0;
        end else begin
            if (m_wl_tvalid && m_wl_tready) m_wl_tvalid <= 1'b0;
            if (m_wh_tvalid && m_wh_tready) m_wh_tvalid <= 1'b0;
            if (m_sc_tvalid && m_sc_tready) m_sc_tvalid <= 1'b0;

            if (!in_replay) begin
                if (s_tvalid && s_tready) begin
                    if (beat_idx == 6'd0) begin
                        sc_buf   <= s_tdata;
                        beat_idx <= 6'd1;
                    end else begin
                        m_wl_tdata  <= s_tdata[255:0];
                        m_wl_tvalid <= 1'b1;
                        m_wh_tdata  <= s_tdata[511:256];
                        m_wh_tvalid <= 1'b1;
                        m_sc_tdata  <= cur_sc;
                        m_sc_tvalid <= 1'b1;
                        beat_idx    <= (beat_idx == 6'd32) ? 6'd0 : (beat_idx + 6'd1);
                        if (need_replay) begin
                            if (rep_cap_idx + 10'd1 == cfg_num_chunks) begin
                                rep_pass     <= 4'd1;
                                rep_cap_idx  <= 10'd0;
                                rep_ra       <= 10'd0;
                                rep_emit_cnt <= 10'd0;
                                rep_pipe_v   <= 1'b0;
                            end else begin
                                rep_cap_idx <= rep_cap_idx + 10'd1;
                            end
                        end
                    end
                end
            end else if (op_active) begin
                if (rep_rd_en) begin
                    rep_ra     <= rep_ra + 10'd1;
                    rep_pipe_v <= 1'b1;
                end else if (rep_pipe_v && out_free) begin
                    rep_pipe_v <= 1'b0;
                end

                if (rep_pipe_v && out_free) begin
                    m_wl_tdata  <= rep_rd_q[255:0];
                    m_wl_tvalid <= 1'b1;
                    m_wh_tdata  <= rep_rd_q[511:256];
                    m_wh_tvalid <= 1'b1;
                    m_sc_tdata  <= rep_rd_q[575:512];
                    m_sc_tvalid <= 1'b1;
                    if (rep_emit_cnt + 10'd1 == cfg_num_chunks) begin
                        rep_pipe_v <= 1'b0;
                        if (rep_pass + 4'd1 == cfg_eff_batch) begin
                            rep_pass    <= 4'd0;
                            rep_cap_idx <= 10'd0;
                        end else begin
                            rep_pass     <= rep_pass + 4'd1;
                            rep_ra       <= 10'd0;
                            rep_emit_cnt <= 10'd0;
                        end
                    end else begin
                        rep_emit_cnt <= rep_emit_cnt + 10'd1;
                    end
                end
            end
        end
    end
endmodule

// ----------------------------------------------------------------------------
// 8. Top-Level `sllm_fabric` Module ("SLL1")
// ----------------------------------------------------------------------------
// ----------------------------------------------------------------------------
// PL DDR4 port: the weight reader, the KV reader, the KV append writer and the host window share
// the memory controller's AXI port (512 b, same clock). Reads: fixed priority host > KV > weights,
// ID = owner (0 weights / append, 1 KV, 2 host); data goes to every owner, valid only to the one
// RID names. Writes: one burst at a time, W follows its AW. A host beat (128 b, any size) becomes
// one 512 b beat with lane strobes (writes) or a lane select (reads). AR, AW, W and R are registered.
// ----------------------------------------------------------------------------
module sllm_mig_port (
    input  wire         clk,
    input  wire         rst_n,
    // Weight reader (ID 0) and KV reader (ID 1): AR and R handshakes; R data is shared
    input  wire [32:0]  w_araddr,  input  wire [7:0] w_arlen,  input  wire w_arvalid, output wire w_arready,
    output wire         w_rvalid,  input  wire       w_rready,
    input  wire [32:0]  k_araddr,  input  wire [7:0] k_arlen,  input  wire k_arvalid, output wire k_arready,
    output wire         k_rvalid,  input  wire       k_rready,
    output reg  [511:0] rdata,     output reg  [1:0] rresp,    output reg  rlast,
    // KV append writer (ID 0)
    input  wire [32:0]  a_awaddr,  input  wire [7:0] a_awlen,  input  wire a_awvalid, output wire a_awready,
    input  wire [511:0] a_wdata,   input  wire       a_wlast,  input  wire a_wvalid,  output wire a_wready,
    output wire [1:0]   a_bresp,   output wire       a_bvalid, input  wire a_bready,
    // Host window (AXI4 slave, 128 b; the low 32 address bits select the PL DDR4 byte)
    input  wire [15:0]  h_awid,    input  wire [39:0] h_awaddr, input wire [7:0] h_awlen, input wire [2:0] h_awsize,
    input  wire         h_awvalid, output wire       h_awready,
    input  wire [127:0] h_wdata,   input  wire [15:0] h_wstrb,  input wire h_wlast,   input wire h_wvalid, output wire h_wready,
    output wire [15:0]  h_bid,     output wire [1:0]  h_bresp,  output wire h_bvalid, input wire h_bready,
    input  wire [15:0]  h_arid,    input  wire [39:0] h_araddr, input wire [7:0] h_arlen, input wire [2:0] h_arsize,
    input  wire         h_arvalid, output wire       h_arready,
    output reg  [15:0]  h_rid,     output reg [127:0] h_rdata,  output reg [1:0] h_rresp, output reg h_rlast,
    output reg          h_rvalid,  input  wire       h_rready,
    // Memory controller (AXI4 master)
    output reg  [1:0]   m_arid,    output reg [32:0] m_araddr,  output reg [7:0] m_arlen, output reg m_arvalid, input wire m_arready,
    input  wire [1:0]   m_rid,     input  wire [511:0] m_rdata, input wire [1:0] m_rresp, input wire m_rlast,
    input  wire         m_rvalid,  output wire       m_rready,
    output reg  [1:0]   m_awid,    output reg [32:0] m_awaddr,  output reg [7:0] m_awlen, output reg m_awvalid, input wire m_awready,
    output reg  [511:0] m_wdata,   output reg [63:0] m_wstrb,   output reg m_wlast,   output reg m_wvalid,  input wire m_wready,
    input  wire [1:0]   m_bid,     input  wire [1:0] m_bresp,   input  wire m_bvalid, output wire m_bready
);
    // ---- Reads ----
    reg        hr_act, hr_issue, hr_wait;
    reg [39:0] hr_addr;
    reg [7:0]  hr_len;
    reg [2:0]  hr_size;
    wire ar_free = !m_arvalid || m_arready;
    wire g_h = ar_free && hr_issue;
    wire g_k = ar_free && !hr_issue && k_arvalid;
    wire g_w = ar_free && !hr_issue && !k_arvalid && w_arvalid;
    assign k_arready = g_k;
    assign w_arready = g_w;
    assign h_arready = !hr_act;

    reg       r_v;
    reg [1:0] r_id;
    wire r_take = r_v && (r_id == 2'd0 ? w_rready : r_id == 2'd1 ? k_rready : hr_wait);
    assign m_rready = !r_v || r_take;
    assign w_rvalid = r_v && r_id == 2'd0;
    assign k_rvalid = r_v && r_id == 2'd1;
    wire [39:0] h_step = 40'd1 << hr_size;  // INCR: the next beat starts at the next size boundary

    always @(posedge clk) begin
        if (m_rready) begin
            rdata <= m_rdata; rresp <= m_rresp; rlast <= m_rlast; r_id <= m_rid;
        end
        if (!rst_n) begin
            m_arvalid <= 1'b0; r_v <= 1'b0;
            hr_act <= 1'b0; hr_issue <= 1'b0; hr_wait <= 1'b0; h_rvalid <= 1'b0;
        end else begin
            if (ar_free) begin
                m_arvalid <= hr_issue || k_arvalid || w_arvalid;
                m_arid    <= hr_issue ? 2'd2 : k_arvalid ? 2'd1 : 2'd0;
                m_araddr  <= hr_issue ? {1'b0, hr_addr[31:6], 6'd0} : k_arvalid ? k_araddr : w_araddr;
                m_arlen   <= hr_issue ? 8'd0 : k_arvalid ? k_arlen : w_arlen;
            end
            if (m_rready) r_v <= m_rvalid;
            if (h_arvalid && !hr_act) begin
                hr_act <= 1'b1; hr_issue <= 1'b1;
                hr_addr <= h_araddr; hr_len <= h_arlen; hr_size <= h_arsize; h_rid <= h_arid;
            end
            if (g_h) begin hr_issue <= 1'b0; hr_wait <= 1'b1; end
            if (r_take && r_id == 2'd2) begin
                hr_wait  <= 1'b0;
                h_rvalid <= 1'b1;
                h_rdata  <= rdata[hr_addr[5:4] * 128 +: 128];
                h_rresp  <= rresp;
                h_rlast  <= hr_len == 8'd0;
            end
            if (h_rvalid && h_rready) begin
                h_rvalid <= 1'b0;
                if (hr_len == 8'd0) hr_act <= 1'b0;
                else begin
                    hr_len   <= hr_len - 8'd1;
                    hr_addr  <= (hr_addr & ~(h_step - 40'd1)) + h_step;
                    hr_issue <= 1'b1;
                end
            end
        end
    end

    // ---- Writes ----
    // Host transactions: beats issue while the next AW waits; B returns per transaction once the
    // controller has answered all its beats (same ID, so in order). Up to 4 transactions in flight.
    reg        hw_act;
    reg [39:0] hw_addr;
    reg [2:0]  hw_size;
    reg [15:0] hw_id;
    reg [8:0]  hw_beats;
    reg [24:0] hb_q [0:3];  // {id, beats} per transaction awaiting its B
    reg [2:0]  hb_wp, hb_rp;
    reg [8:0]  hb_cnt;
    reg [1:0]  hb_err;
    wire hb_full = (hb_wp - hb_rp) == 3'd4;
    wire [24:0] hb_head = hb_q[hb_rp[1:0]];

    reg  wb_busy;  // a KV append burst owns the W channel
    wire aw_free = !m_awvalid || m_awready;
    wire w_free  = !m_wvalid || m_wready;
    // Host beats pass one input register and issue only from registered state: no controller ready and no
    // PS valid reaches the other side in the same clock (both crossed the die and set the worst paths).
    reg         hq_v, hq_l;
    reg [127:0] hq_d;
    reg [15:0]  hq_s;
    wire g_a  = aw_free && !wb_busy && a_awvalid;
    wire g_hw = !m_awvalid && !m_wvalid && !wb_busy && !a_awvalid && hw_act && hq_v && !hb_full;
    assign a_awready = g_a;
    assign a_wready  = wb_busy && w_free;
    assign h_awready = !hw_act;
    assign h_wready  = !hq_v;
    wire [39:0] hw_step = 40'd1 << hw_size;

    assign a_bvalid = m_bvalid && m_bid == 2'd0;
    assign a_bresp  = m_bresp;
    wire hb_done = (hb_wp != hb_rp) && hb_cnt == hb_head[8:0];
    assign m_bready = m_bid == 2'd0 ? a_bready : !hb_done;  // a finished host transaction answers first
    wire hb_fire = m_bvalid && m_bid == 2'd2 && !hb_done;
    assign h_bvalid = hb_done;
    assign h_bid    = hb_head[24:9];
    assign h_bresp  = hb_err;

    always @(posedge clk) begin
        if (g_hw && hq_l) hb_q[hb_wp[1:0]] <= {hw_id, hw_beats + 9'd1};
        if (h_wvalid && !hq_v) begin hq_d <= h_wdata; hq_s <= h_wstrb; hq_l <= h_wlast; end
        if (!rst_n) begin
            m_awvalid <= 1'b0; m_wvalid <= 1'b0; wb_busy <= 1'b0; hw_act <= 1'b0; hq_v <= 1'b0;
            hb_wp <= 3'd0; hb_rp <= 3'd0; hb_cnt <= 9'd0; hb_err <= 2'd0;
        end else begin
            if (m_awready) m_awvalid <= 1'b0;
            if (m_wready)  m_wvalid  <= 1'b0;
            if (g_a) begin
                m_awvalid <= 1'b1; m_awid <= 2'd0; m_awaddr <= a_awaddr; m_awlen <= a_awlen; wb_busy <= 1'b1;
            end
            if (a_wvalid && a_wready) begin
                m_wvalid <= 1'b1; m_wdata <= a_wdata; m_wstrb <= {64{1'b1}}; m_wlast <= a_wlast;
                if (a_wlast) wb_busy <= 1'b0;
            end
            if (h_awvalid && !hw_act) begin
                hw_act <= 1'b1; hw_addr <= h_awaddr; hw_size <= h_awsize; hw_id <= h_awid; hw_beats <= 9'd0;
            end
            if (h_wvalid && !hq_v) hq_v <= 1'b1;
            if (g_hw) begin
                m_awvalid <= 1'b1; m_awid <= 2'd2; m_awaddr <= {1'b0, hw_addr[31:6], 6'd0}; m_awlen <= 8'd0;
                m_wvalid  <= 1'b1; m_wdata <= {4{hq_d}}; m_wstrb <= {48'd0, hq_s} << {hw_addr[5:4], 4'd0}; m_wlast <= 1'b1;
                hw_addr   <= (hw_addr & ~(hw_step - 40'd1)) + hw_step;
                hw_beats  <= hw_beats + 9'd1;
                hq_v      <= 1'b0;
                if (hq_l) begin hw_act <= 1'b0; hb_wp <= hb_wp + 3'd1; end
            end
            if (hb_done && h_bready) begin
                hb_rp <= hb_rp + 3'd1; hb_err <= 2'd0; hb_cnt <= 9'd0;
            end else if (hb_fire) begin
                hb_cnt <= hb_cnt + 9'd1;
                if (m_bresp != 2'b00) hb_err <= m_bresp;
            end
        end
    end
endmodule

module sllm_fabric (
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME clk, ASSOCIATED_RESET rst_n, ASSOCIATED_BUSIF s_axi_ctrl:m_axi_hp0:m_axi_hp1:m_axi_hp2:m_axi_hp3:s_axi_host:m_axi_mig:m_axis_gemv_ps_cmd:m_axis_gemv_ps_act:m_axis_gemv_ps_w_lo:m_axis_gemv_ps_w_hi:m_axis_gemv_ps_scale:s_axis_gemv_ps_out:m_axis_gemv_pl_cmd:m_axis_gemv_pl_act:m_axis_gemv_pl_w_lo:m_axis_gemv_pl_w_hi:m_axis_gemv_pl_scale:s_axis_gemv_pl_out:m_axis_norm_cmd:m_axis_norm_a:m_axis_norm_b:s_axis_norm_out:m_axis_gqa_qkv:m_axis_attn_desc:m_axis_attn_res:s_axis_attn_ra_cmd:s_axis_attn_kv_cmd:m_axis_attn_kv:s_axis_attn_app_cmd:s_axis_attn_app:s_axis_attn_uram_w:s_axis_attn_done" *)
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 clk CLK" *)
    input  wire         clk,
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME rst_n, POLARITY ACTIVE_LOW" *)
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 rst_n RST" *)
    input  wire         rst_n,

    input  wire         ddr4_calib_done,

    // AXI4-Lite Control Slave (128 KB @ 0xA000_0000: CSR + IO_BRAM + DESC_BRAM)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME s_axi_ctrl, PROTOCOL AXI4LITE, DATA_WIDTH 32, ADDR_WIDTH 17" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWADDR" *)  input  wire [16:0]  s_axi_ctrl_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWPROT" *)  input  wire [2:0]   s_axi_ctrl_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWVALID" *) input  wire         s_axi_ctrl_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl AWREADY" *) output wire         s_axi_ctrl_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WDATA" *)   input  wire [31:0]  s_axi_ctrl_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WSTRB" *)   input  wire [3:0]   s_axi_ctrl_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WVALID" *)  input  wire         s_axi_ctrl_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl WREADY" *)  output wire         s_axi_ctrl_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl BRESP" *)   output wire [1:0]   s_axi_ctrl_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl BVALID" *)  output reg          s_axi_ctrl_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl BREADY" *)  input  wire         s_axi_ctrl_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARADDR" *)  input  wire [16:0]  s_axi_ctrl_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARPROT" *)  input  wire [2:0]   s_axi_ctrl_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARVALID" *) input  wire         s_axi_ctrl_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl ARREADY" *) output wire         s_axi_ctrl_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RDATA" *)   output reg  [31:0]  s_axi_ctrl_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RRESP" *)   output wire [1:0]   s_axi_ctrl_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RVALID" *)  output reg          s_axi_ctrl_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_ctrl RREADY" *)  input  wire         s_axi_ctrl_rready,

    // PS DDR4 Master HP0 (128-bit Read-Only, 40-bit addr -> DDR_LOW + DDR_HIGH)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_hp0, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 49, ID_WIDTH 6, READ_WRITE_MODE READ_ONLY, SUPPORTS_NARROW_BURST 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARID" *)     output wire [5:0]   m_axi_hp0_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARADDR" *)   output wire [48:0]  m_axi_hp0_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARLEN" *)    output wire [7:0]   m_axi_hp0_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARSIZE" *)   output wire [2:0]   m_axi_hp0_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARBURST" *)  output wire [1:0]   m_axi_hp0_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARLOCK" *)   output wire         m_axi_hp0_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARCACHE" *)  output wire [3:0]   m_axi_hp0_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARPROT" *)   output wire [2:0]   m_axi_hp0_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARQOS" *)    output wire [3:0]   m_axi_hp0_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARVALID" *)  output wire         m_axi_hp0_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 ARREADY" *)  input  wire         m_axi_hp0_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 RID" *)      input  wire [5:0]   m_axi_hp0_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 RDATA" *)    input  wire [127:0] m_axi_hp0_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 RRESP" *)    input  wire [1:0]   m_axi_hp0_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 RLAST" *)    input  wire         m_axi_hp0_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 RVALID" *)   input  wire         m_axi_hp0_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp0 RREADY" *)   output wire         m_axi_hp0_rready,

    // PS DDR4 Master HP1 (128-bit Read-Only, 40-bit addr)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_hp1, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 49, ID_WIDTH 6, READ_WRITE_MODE READ_ONLY, SUPPORTS_NARROW_BURST 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARID" *)     output wire [5:0]   m_axi_hp1_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARADDR" *)   output wire [48:0]  m_axi_hp1_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARLEN" *)    output wire [7:0]   m_axi_hp1_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARSIZE" *)   output wire [2:0]   m_axi_hp1_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARBURST" *)  output wire [1:0]   m_axi_hp1_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARLOCK" *)   output wire         m_axi_hp1_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARCACHE" *)  output wire [3:0]   m_axi_hp1_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARPROT" *)   output wire [2:0]   m_axi_hp1_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARQOS" *)    output wire [3:0]   m_axi_hp1_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARVALID" *)  output wire         m_axi_hp1_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 ARREADY" *)  input  wire         m_axi_hp1_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 RID" *)      input  wire [5:0]   m_axi_hp1_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 RDATA" *)    input  wire [127:0] m_axi_hp1_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 RRESP" *)    input  wire [1:0]   m_axi_hp1_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 RLAST" *)    input  wire         m_axi_hp1_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 RVALID" *)   input  wire         m_axi_hp1_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp1 RREADY" *)   output wire         m_axi_hp1_rready,

    // PS DDR4 Master HP2 (128-bit Read-Only, 40-bit addr)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_hp2, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 49, ID_WIDTH 6, READ_WRITE_MODE READ_ONLY, SUPPORTS_NARROW_BURST 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARID" *)     output wire [5:0]   m_axi_hp2_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARADDR" *)   output wire [48:0]  m_axi_hp2_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARLEN" *)    output wire [7:0]   m_axi_hp2_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARSIZE" *)   output wire [2:0]   m_axi_hp2_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARBURST" *)  output wire [1:0]   m_axi_hp2_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARLOCK" *)   output wire         m_axi_hp2_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARCACHE" *)  output wire [3:0]   m_axi_hp2_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARPROT" *)   output wire [2:0]   m_axi_hp2_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARQOS" *)    output wire [3:0]   m_axi_hp2_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARVALID" *)  output wire         m_axi_hp2_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 ARREADY" *)  input  wire         m_axi_hp2_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 RID" *)      input  wire [5:0]   m_axi_hp2_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 RDATA" *)    input  wire [127:0] m_axi_hp2_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 RRESP" *)    input  wire [1:0]   m_axi_hp2_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 RLAST" *)    input  wire         m_axi_hp2_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 RVALID" *)   input  wire         m_axi_hp2_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp2 RREADY" *)   output wire         m_axi_hp2_rready,

    // PS DDR4 Master HP3 (128-bit Read-Only, 40-bit addr: Col-Reader P3 + Aux Norm/Copy)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_hp3, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 49, ID_WIDTH 6, READ_WRITE_MODE READ_ONLY, SUPPORTS_NARROW_BURST 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARID" *)     output wire [5:0]   m_axi_hp3_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARADDR" *)   output wire [48:0]  m_axi_hp3_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARLEN" *)    output wire [7:0]   m_axi_hp3_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARSIZE" *)   output wire [2:0]   m_axi_hp3_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARBURST" *)  output wire [1:0]   m_axi_hp3_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARLOCK" *)   output wire         m_axi_hp3_arlock,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARCACHE" *)  output wire [3:0]   m_axi_hp3_arcache,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARPROT" *)   output wire [2:0]   m_axi_hp3_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARQOS" *)    output wire [3:0]   m_axi_hp3_arqos,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARVALID" *)  output wire         m_axi_hp3_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 ARREADY" *)  input  wire         m_axi_hp3_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 RID" *)      input  wire [5:0]   m_axi_hp3_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 RDATA" *)    input  wire [127:0] m_axi_hp3_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 RRESP" *)    input  wire [1:0]   m_axi_hp3_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 RLAST" *)    input  wire         m_axi_hp3_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 RVALID" *)   input  wire         m_axi_hp3_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_hp3 RREADY" *)   output wire         m_axi_hp3_rready,

    // Host window into PL DDR4 (PS HPM1, 128-bit AXI4; weight load and embedding rows)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME s_axi_host, PROTOCOL AXI4, DATA_WIDTH 128, ADDR_WIDTH 40, ID_WIDTH 16, READ_WRITE_MODE READ_WRITE, SUPPORTS_NARROW_BURST 1" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host AWID" *) input  wire [15:0]    s_axi_host_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host AWADDR" *) input  wire [39:0]    s_axi_host_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host AWLEN" *) input  wire [7:0]     s_axi_host_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host AWSIZE" *) input  wire [2:0]     s_axi_host_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host AWVALID" *) input  wire           s_axi_host_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host AWREADY" *) output wire           s_axi_host_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host WDATA" *) input  wire [127:0]   s_axi_host_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host WSTRB" *) input  wire [15:0]    s_axi_host_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host WLAST" *) input  wire           s_axi_host_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host WVALID" *) input  wire           s_axi_host_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host WREADY" *) output wire           s_axi_host_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host BID" *) output wire [15:0]    s_axi_host_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host BRESP" *) output wire [1:0]     s_axi_host_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host BVALID" *) output wire           s_axi_host_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host BREADY" *) input  wire           s_axi_host_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host ARID" *) input  wire [15:0]    s_axi_host_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host ARADDR" *) input  wire [39:0]    s_axi_host_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host ARLEN" *) input  wire [7:0]     s_axi_host_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host ARSIZE" *) input  wire [2:0]     s_axi_host_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host ARVALID" *) input  wire           s_axi_host_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host ARREADY" *) output wire           s_axi_host_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host RID" *) output wire [15:0]    s_axi_host_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host RDATA" *) output wire [127:0]   s_axi_host_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host RRESP" *) output wire [1:0]     s_axi_host_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host RLAST" *) output wire           s_axi_host_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host RVALID" *) output wire           s_axi_host_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axi_host RREADY" *) input  wire           s_axi_host_rready,

    // PL DDR4 memory controller port (512-bit AXI4, shared by weights, KV reads, KV append, host)
    (* X_INTERFACE_PARAMETER = "XIL_INTERFACENAME m_axi_mig, PROTOCOL AXI4, DATA_WIDTH 512, ADDR_WIDTH 33, ID_WIDTH 2, MAX_BURST_LENGTH 64, READ_WRITE_MODE READ_WRITE, SUPPORTS_NARROW_BURST 0" *)
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWID" *) output wire [1:0]     m_axi_mig_awid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWADDR" *) output wire [32:0]    m_axi_mig_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWLEN" *) output wire [7:0]     m_axi_mig_awlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWSIZE" *) output wire [2:0]     m_axi_mig_awsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWBURST" *) output wire [1:0]     m_axi_mig_awburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWVALID" *) output wire           m_axi_mig_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig AWREADY" *) input  wire           m_axi_mig_awready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig WDATA" *) output wire [511:0]   m_axi_mig_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig WSTRB" *) output wire [63:0]    m_axi_mig_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig WLAST" *) output wire           m_axi_mig_wlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig WVALID" *) output wire           m_axi_mig_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig WREADY" *) input  wire           m_axi_mig_wready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig BID" *) input  wire [1:0]     m_axi_mig_bid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig BRESP" *) input  wire [1:0]     m_axi_mig_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig BVALID" *) input  wire           m_axi_mig_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig BREADY" *) output wire           m_axi_mig_bready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARID" *) output wire [1:0]     m_axi_mig_arid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARADDR" *) output wire [32:0]    m_axi_mig_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARLEN" *) output wire [7:0]     m_axi_mig_arlen,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARSIZE" *) output wire [2:0]     m_axi_mig_arsize,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARBURST" *) output wire [1:0]     m_axi_mig_arburst,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARVALID" *) output wire           m_axi_mig_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig ARREADY" *) input  wire           m_axi_mig_arready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig RID" *) input  wire [1:0]     m_axi_mig_rid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig RDATA" *) input  wire [511:0]   m_axi_mig_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig RRESP" *) input  wire [1:0]     m_axi_mig_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig RLAST" *) input  wire           m_axi_mig_rlast,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig RVALID" *) input  wire           m_axi_mig_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 m_axi_mig RREADY" *) output wire           m_axi_mig_rready,

    // Siderix Core 0: gemv_ps (sllm_gemv_512)
    output reg  [63:0]  m_axis_gemv_ps_cmd_tdata,   output reg  m_axis_gemv_ps_cmd_tvalid,   input  wire m_axis_gemv_ps_cmd_tready,
    output wire [63:0]  m_axis_gemv_ps_act_tdata,   output wire m_axis_gemv_ps_act_tvalid,   input  wire m_axis_gemv_ps_act_tready,
    output wire [255:0] m_axis_gemv_ps_w_lo_tdata,  output wire m_axis_gemv_ps_w_lo_tvalid,  input  wire m_axis_gemv_ps_w_lo_tready,
    output wire [255:0] m_axis_gemv_ps_w_hi_tdata,  output wire m_axis_gemv_ps_w_hi_tvalid,  input  wire m_axis_gemv_ps_w_hi_tready,
    output wire [63:0]  m_axis_gemv_ps_scale_tdata, output wire m_axis_gemv_ps_scale_tvalid, input  wire m_axis_gemv_ps_scale_tready,
    input  wire [63:0]  s_axis_gemv_ps_out_tdata,   input  wire s_axis_gemv_ps_out_tvalid,   input  wire s_axis_gemv_ps_out_tlast, output wire s_axis_gemv_ps_out_tready,

    // Siderix Core 1: gemv_pl (sllm_gemv_512)
    output reg  [63:0]  m_axis_gemv_pl_cmd_tdata,   output reg  m_axis_gemv_pl_cmd_tvalid,   input  wire m_axis_gemv_pl_cmd_tready,
    output wire [63:0]  m_axis_gemv_pl_act_tdata,   output wire m_axis_gemv_pl_act_tvalid,   input  wire m_axis_gemv_pl_act_tready,
    output wire [255:0] m_axis_gemv_pl_w_lo_tdata,  output wire m_axis_gemv_pl_w_lo_tvalid,  input  wire m_axis_gemv_pl_w_lo_tready,
    output wire [255:0] m_axis_gemv_pl_w_hi_tdata,  output wire m_axis_gemv_pl_w_hi_tvalid,  input  wire m_axis_gemv_pl_w_hi_tready,
    output wire [63:0]  m_axis_gemv_pl_scale_tdata, output wire m_axis_gemv_pl_scale_tvalid, input  wire m_axis_gemv_pl_scale_tready,
    input  wire [63:0]  s_axis_gemv_pl_out_tdata,   input  wire s_axis_gemv_pl_out_tvalid,   input  wire s_axis_gemv_pl_out_tlast, output wire s_axis_gemv_pl_out_tready,

    // Siderix Vector/Norm: vec_norm (sllm_vec_norm)
    output reg  [63:0]  m_axis_norm_cmd_tdata,      output reg  m_axis_norm_cmd_tvalid,      input  wire m_axis_norm_cmd_tready,
    output wire [63:0]  m_axis_norm_a_tdata,        output wire m_axis_norm_a_tvalid,        input  wire m_axis_norm_a_tready,
    output wire [63:0]  m_axis_norm_b_tdata,        output wire m_axis_norm_b_tvalid,        input  wire m_axis_norm_b_tready,
    input  wire [63:0]  s_axis_norm_out_tdata,      input  wire s_axis_norm_out_tvalid,      input  wire s_axis_norm_out_tlast,   output wire s_axis_norm_out_tready,

    // Attention: gqa (sllm_gqa_rope) QKV from URAM reader A; attention lane control (sllm_ctl)
    output wire [63:0]  m_axis_gqa_qkv_tdata,       output wire m_axis_gqa_qkv_tvalid,       input  wire m_axis_gqa_qkv_tready,
    output reg  [255:0] m_axis_attn_desc_tdata,     output reg  m_axis_attn_desc_tvalid,     input  wire m_axis_attn_desc_tready,
    output wire [95:0]  m_axis_attn_res_tdata,      output wire m_axis_attn_res_tvalid,      input  wire m_axis_attn_res_tready,
    input  wire [63:0]  s_axis_attn_ra_cmd_tdata,   input  wire s_axis_attn_ra_cmd_tvalid,   output wire s_axis_attn_ra_cmd_tready,
    input  wire [63:0]  s_axis_attn_kv_cmd_tdata,   input  wire s_axis_attn_kv_cmd_tvalid,   output wire s_axis_attn_kv_cmd_tready,
    output wire [511:0] m_axis_attn_kv_tdata,       output wire m_axis_attn_kv_tvalid,       input  wire m_axis_attn_kv_tready,
    input  wire [63:0]  s_axis_attn_app_cmd_tdata,  input  wire s_axis_attn_app_cmd_tvalid,  output wire s_axis_attn_app_cmd_tready,
    input  wire [511:0] s_axis_attn_app_tdata,      input  wire s_axis_attn_app_tvalid,      output wire s_axis_attn_app_tready,
    input  wire [95:0]  s_axis_attn_uram_w_tdata,   input  wire s_axis_attn_uram_w_tvalid,   output wire s_axis_attn_uram_w_tready,
    input  wire [31:0]  s_axis_attn_done_tdata,     input  wire s_axis_attn_done_tvalid,     output wire s_axis_attn_done_tready
);
    // ------------------------------------------------------------------------
    // Constants & Safe CDC for MIG c0_init_calib_complete
    // ------------------------------------------------------------------------
    localparam [31:0] SLLM_VERSION = 32'h534C_4C31; // "SLL1" ABI family
    localparam [31:0] SLLM_CAPS    = 32'h0208_0B16; // +bit8: SWING, +bit9: B-Replay, +bit11: NORM_ACT_TEE

    localparam [3:0] OP_COPY_IO       = 4'd0;
    localparam [3:0] OP_GEMV_LOAD_ACT = 4'd1;
    localparam [3:0] OP_GEMV_RUN      = 4'd2;
    localparam [3:0] OP_VEC_NORM      = 4'd3;
    localparam [3:0] OP_GQA_ROPE      = 4'd4;
    localparam [3:0] OP_BW_BENCH      = 4'd5;
    localparam [3:0] OP_GEMV_SWING    = 4'd6;

    wire ddr4_calib_sync;
    `ifdef SIMULATION
        reg [1:0] calib_sr;
        always @(posedge clk) begin
            if (!rst_n) calib_sr <= 2'b00;
            else calib_sr <= {calib_sr[0], ddr4_calib_done};
        end
        assign ddr4_calib_sync = calib_sr[1];
    `else
        xpm_cdc_single #(
            .DEST_SYNC_FF(2),
            .INIT_SYNC_FF(0),
            .SIM_ASSERT_CHK(0),
            .SRC_INPUT_REG(0)
        ) u_cdc_calib (
            .dest_out(ddr4_calib_sync),
            .dest_clk(clk),
            .src_clk(1'b0),
            .src_in(ddr4_calib_done)
        );
    `endif

    // ------------------------------------------------------------------------
    // CSRs & On-Chip Memories (IO_BRAM: 4096x64b, DESC_BRAM: 2048x256b)
    // ------------------------------------------------------------------------
    reg        reg_busy, reg_done;
    reg [15:0] reg_desc_count;
    reg [63:0] reg_cycles;
    reg [4:0]  reg_ps_btt_log2;  // default 14 (16 KiB)
    reg [7:0]  reg_ps_arlen_m1;  // default 15 (AFI 16-beat)
    reg [4:0]  reg_ps_max_out;   // default 8
    reg [3:0]  reg_ps_arqos;     // default 0
    reg [7:0]  reg_pl_arlen_m1;  // default 63 (4 KiB on 512b)
    reg [4:0]  reg_pl_max_out;   // default 8
    reg [3:0]  reg_pl_arqos;     // default 0
    reg [31:0] reg_ps_ar_cnt, reg_ps_r_cnt, reg_ps_stall_cnt;
    reg [31:0] reg_pl_ar_cnt, reg_pl_r_cnt, reg_pl_stall_cnt;
    reg [63:0] reg_bench_csum;
    reg [31:0] reg_swing_stats;     // last OP_GEMV_SWING: {6'd0, pl_tiles[9:0], 6'd0, ps_tiles[9:0]}
    reg [31:0] reg_swing_total_ps;  // cumulative PS tiles claimed since host_start_pulse
    reg [31:0] reg_swing_total_pl;  // cumulative PL tiles claimed since host_start_pulse
    reg        clear_err_pulse;

    (* ram_style = "block" *) reg [31:0] io_bram_lo [0:4095];
    (* ram_style = "block" *) reg [31:0] io_bram_hi [0:4095];
    (* ram_style = "block", cascade_height = 1 *) reg [31:0] desc_bram [0:16383]; // 2048 descs x 8w, 0 cascade!

    // ------------------------------------------------------------------------
    // 4 x URAM288 Activation/Scratch/PLE Banks (32 URAM288 = 1 MiB)
    // ------------------------------------------------------------------------
    reg        u_we [0:3];
    reg [14:0] u_wa [0:3];
    reg [63:0] u_wd [0:3];
    reg        u_re [0:3];
    reg [14:0] u_ra [0:3];
    wire [63:0] u_rd [0:3];

    genvar gb;
    generate
        for (gb = 0; gb < 4; gb = gb + 1) begin : gen_uram
            sllm_uram_64 u_bank (
                .clk(clk),
                .we(u_we[gb]), .wa(u_wa[gb]), .wd(u_wd[gb]),
                .re(u_re[gb]), .ra(u_ra[gb]), .rd(u_rd[gb])
            );
        end
    endgenerate

    // Two general-purpose URAM stream readers (Reader A & Reader B)
    reg         ra_start, rb_start;
    reg  [1:0]  ra_bank, rb_bank;
    reg  [14:0] ra_off, rb_off;
    reg  [15:0] ra_cnt, rb_cnt;
    wire        ra_re, rb_re;
    wire [14:0] ra_addr, rb_addr;
    wire [63:0] ra_tdata, rb_tdata;
    wire        ra_tvalid, rb_tvalid;
    wire        ra_tready, rb_tready;
    wire        ra_active, rb_active;

    sllm_ram_reader u_rd_a (
        .clk(clk), .rst_n(rst_n),
        .start(ra_start), .start_addr(ra_off), .start_count(ra_cnt),
        .ram_re(ra_re), .ram_ra(ra_addr), .ram_rd(u_rd[ra_bank]),
        .m_tdata(ra_tdata), .m_tvalid(ra_tvalid), .m_tready(ra_tready),
        .active(ra_active)
    );
    sllm_ram_reader u_rd_b (
        .clk(clk), .rst_n(rst_n),
        .start(rb_start), .start_addr(rb_off), .start_count(rb_cnt),
        .ram_re(rb_re), .ram_ra(rb_addr), .ram_rd(u_rd[rb_bank]),
        .m_tdata(rb_tdata), .m_tvalid(rb_tvalid), .m_tready(rb_tready),
        .active(rb_active)
    );

    // ------------------------------------------------------------------------
    // PS Column-Aligned 4x128b Reader + Shared HP3 Aux R/W + PL 512b MIG R/W
    // ------------------------------------------------------------------------
    reg         ps_col_start, ps_col_disjoint;
    reg  [39:0] ps_col_addr;
    reg  [31:0] ps_col_bytes;
    wire        c0_v, c1_v, c2_v, c3_v, c0_r, c1_r, c2_r, c3_r;
    wire [39:0] c0_a, c1_a, c2_a, c3_a;
    wire [31:0] c0_b, c1_b, c2_b, c3_b;
    wire        b0_busy, b1_busy, b2_busy, b3_busy;
    wire [127:0] p0_d, p1_d, p2_d, p3_d;
    wire        p0_v, p1_v, p2_v, p3_v, p0_r, p1_r, p2_r, p3_r;
    wire        ar0_p, ar1_p, ar2_p, ar3_p, r0_p, r1_p, r2_p, r3_p, st0_p, st1_p, st2_p, st3_p;
    wire        err_hp0, err_hp1, err_hp2, err_hp3_r;

    // HP3 shared read command mux (col-reader during GEMV/BENCH vs aux during NORM/COPY)
    reg         aux_ps_rd_v;
    reg  [39:0] aux_ps_rd_a;
    reg  [31:0] aux_ps_rd_b;
    reg         hp3_aux_mode; // 0 = col_reader P3, 1 = aux (COPY/NORM)

    wire        hp3_cmd_v = hp3_aux_mode ? aux_ps_rd_v : c3_v;
    wire [39:0] hp3_cmd_a = hp3_aux_mode ? aux_ps_rd_a : c3_a;
    wire [31:0] hp3_cmd_b = hp3_aux_mode ? aux_ps_rd_b : c3_b;
    wire        hp3_cmd_r;
    assign c3_r = hp3_aux_mode ? 1'b0 : hp3_cmd_r;
    wire        aux_ps_rd_r = hp3_aux_mode ? hp3_cmd_r : 1'b0;

    wire        aux_ps_tready;
    wire        hp3_out_r = hp3_aux_mode ? aux_ps_tready : p3_r;
    wire        p3_v_col  = hp3_aux_mode ? 1'b0 : p3_v;
    wire        aux_ps_v  = hp3_aux_mode ? p3_v : 1'b0;

    sllm_axi_rd_master #(.ADDR_W(40), .DATA_W(128), .BEAT_SHIFT(4)) u_hp0 (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .cmd_valid(c0_v), .cmd_ready(c0_r), .cmd_addr(c0_a), .cmd_bytes(c0_b),
        .cfg_arlen_m1(reg_ps_arlen_m1), .cfg_max_out(reg_ps_max_out), .cfg_arqos(reg_ps_arqos),
        .m_axi_arid(m_axi_hp0_arid[3:0]), .m_axi_araddr(m_axi_hp0_araddr[39:0]), .m_axi_arlen(m_axi_hp0_arlen),
        .m_axi_arsize(m_axi_hp0_arsize), .m_axi_arburst(m_axi_hp0_arburst), .m_axi_arlock(m_axi_hp0_arlock),
        .m_axi_arcache(m_axi_hp0_arcache), .m_axi_arprot(m_axi_hp0_arprot), .m_axi_arqos(m_axi_hp0_arqos),
        .m_axi_arvalid(m_axi_hp0_arvalid), .m_axi_arready(m_axi_hp0_arready),
        .m_axi_rid(m_axi_hp0_rid[3:0]), .m_axi_rdata(m_axi_hp0_rdata), .m_axi_rresp(m_axi_hp0_rresp),
        .m_axi_rlast(m_axi_hp0_rlast), .m_axi_rvalid(m_axi_hp0_rvalid), .m_axi_rready(m_axi_hp0_rready),
        .m_tdata(p0_d), .m_tvalid(p0_v), .m_tready(p0_r),
        .busy(b0_busy), .ar_fire_pulse(ar0_p), .r_fire_pulse(r0_p), .r_stall_pulse(st0_p), .err_sticky(err_hp0)
    );
    sllm_axi_rd_master #(.ADDR_W(40), .DATA_W(128), .BEAT_SHIFT(4)) u_hp1 (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .cmd_valid(c1_v), .cmd_ready(c1_r), .cmd_addr(c1_a), .cmd_bytes(c1_b),
        .cfg_arlen_m1(reg_ps_arlen_m1), .cfg_max_out(reg_ps_max_out), .cfg_arqos(reg_ps_arqos),
        .m_axi_arid(m_axi_hp1_arid[3:0]), .m_axi_araddr(m_axi_hp1_araddr[39:0]), .m_axi_arlen(m_axi_hp1_arlen),
        .m_axi_arsize(m_axi_hp1_arsize), .m_axi_arburst(m_axi_hp1_arburst), .m_axi_arlock(m_axi_hp1_arlock),
        .m_axi_arcache(m_axi_hp1_arcache), .m_axi_arprot(m_axi_hp1_arprot), .m_axi_arqos(m_axi_hp1_arqos),
        .m_axi_arvalid(m_axi_hp1_arvalid), .m_axi_arready(m_axi_hp1_arready),
        .m_axi_rid(m_axi_hp1_rid[3:0]), .m_axi_rdata(m_axi_hp1_rdata), .m_axi_rresp(m_axi_hp1_rresp),
        .m_axi_rlast(m_axi_hp1_rlast), .m_axi_rvalid(m_axi_hp1_rvalid), .m_axi_rready(m_axi_hp1_rready),
        .m_tdata(p1_d), .m_tvalid(p1_v), .m_tready(p1_r),
        .busy(b1_busy), .ar_fire_pulse(ar1_p), .r_fire_pulse(r1_p), .r_stall_pulse(st1_p), .err_sticky(err_hp1)
    );
    sllm_axi_rd_master #(.ADDR_W(40), .DATA_W(128), .BEAT_SHIFT(4)) u_hp2 (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .cmd_valid(c2_v), .cmd_ready(c2_r), .cmd_addr(c2_a), .cmd_bytes(c2_b),
        .cfg_arlen_m1(reg_ps_arlen_m1), .cfg_max_out(reg_ps_max_out), .cfg_arqos(reg_ps_arqos),
        .m_axi_arid(m_axi_hp2_arid[3:0]), .m_axi_araddr(m_axi_hp2_araddr[39:0]), .m_axi_arlen(m_axi_hp2_arlen),
        .m_axi_arsize(m_axi_hp2_arsize), .m_axi_arburst(m_axi_hp2_arburst), .m_axi_arlock(m_axi_hp2_arlock),
        .m_axi_arcache(m_axi_hp2_arcache), .m_axi_arprot(m_axi_hp2_arprot), .m_axi_arqos(m_axi_hp2_arqos),
        .m_axi_arvalid(m_axi_hp2_arvalid), .m_axi_arready(m_axi_hp2_arready),
        .m_axi_rid(m_axi_hp2_rid[3:0]), .m_axi_rdata(m_axi_hp2_rdata), .m_axi_rresp(m_axi_hp2_rresp),
        .m_axi_rlast(m_axi_hp2_rlast), .m_axi_rvalid(m_axi_hp2_rvalid), .m_axi_rready(m_axi_hp2_rready),
        .m_tdata(p2_d), .m_tvalid(p2_v), .m_tready(p2_r),
        .busy(b2_busy), .ar_fire_pulse(ar2_p), .r_fire_pulse(r2_p), .r_stall_pulse(st2_p), .err_sticky(err_hp2)
    );
    sllm_axi_rd_master #(.ADDR_W(40), .DATA_W(128), .BEAT_SHIFT(4)) u_hp3_rd (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .cmd_valid(hp3_cmd_v), .cmd_ready(hp3_cmd_r), .cmd_addr(hp3_cmd_a), .cmd_bytes(hp3_cmd_b),
        .cfg_arlen_m1(reg_ps_arlen_m1), .cfg_max_out(reg_ps_max_out), .cfg_arqos(reg_ps_arqos),
        .m_axi_arid(m_axi_hp3_arid[3:0]), .m_axi_araddr(m_axi_hp3_araddr[39:0]), .m_axi_arlen(m_axi_hp3_arlen),
        .m_axi_arsize(m_axi_hp3_arsize), .m_axi_arburst(m_axi_hp3_arburst), .m_axi_arlock(m_axi_hp3_arlock),
        .m_axi_arcache(m_axi_hp3_arcache), .m_axi_arprot(m_axi_hp3_arprot), .m_axi_arqos(m_axi_hp3_arqos),
        .m_axi_arvalid(m_axi_hp3_arvalid), .m_axi_arready(m_axi_hp3_arready),
        .m_axi_rid(m_axi_hp3_rid[3:0]), .m_axi_rdata(m_axi_hp3_rdata), .m_axi_rresp(m_axi_hp3_rresp),
        .m_axi_rlast(m_axi_hp3_rlast), .m_axi_rvalid(m_axi_hp3_rvalid), .m_axi_rready(m_axi_hp3_rready),
        .m_tdata(p3_d), .m_tvalid(p3_v), .m_tready(hp3_out_r),
        .busy(b3_busy), .ar_fire_pulse(ar3_p), .r_fire_pulse(r3_p), .r_stall_pulse(st3_p), .err_sticky(err_hp3_r)
    );

    wire [511:0] ps_col_tdata;
    wire         ps_col_tvalid, ps_col_tready, ps_col_busy;
    sllm_ps_col_reader u_ps_col (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .start(ps_col_start), .start_addr(ps_col_addr), .start_bytes(ps_col_bytes),
        .layout_disjoint(ps_col_disjoint),
        .cfg_btt_log2(reg_ps_btt_log2), .cfg_arlen_m1(reg_ps_arlen_m1),
        .cfg_max_out(reg_ps_max_out), .cfg_arqos(reg_ps_arqos),
        .c0_valid(c0_v), .c0_ready(c0_r), .c0_addr(c0_a), .c0_bytes(c0_b),
        .c1_valid(c1_v), .c1_ready(c1_r), .c1_addr(c1_a), .c1_bytes(c1_b),
        .c2_valid(c2_v), .c2_ready(c2_r), .c2_addr(c2_a), .c2_bytes(c2_b),
        .c3_valid(c3_v), .c3_ready(c3_r), .c3_addr(c3_a), .c3_bytes(c3_b),
        .b0_busy(b0_busy), .b1_busy(b1_busy), .b2_busy(b2_busy), .b3_busy(hp3_aux_mode ? 1'b0 : b3_busy),
        .s0_tdata(p0_d), .s0_tvalid(p0_v), .s0_tready(p0_r),
        .s1_tdata(p1_d), .s1_tvalid(p1_v), .s1_tready(p1_r),
        .s2_tdata(p2_d), .s2_tvalid(p2_v), .s2_tready(p2_r),
        .s3_tdata(p3_d), .s3_tvalid(p3_v_col), .s3_tready(p3_r),
        .m_tdata(ps_col_tdata), .m_tvalid(ps_col_tvalid), .m_tready(ps_col_tready),
        .busy(ps_col_busy)
    );

    // The four HP masters drive the PS ports directly (49-bit address, 6-bit ID)
    assign m_axi_hp0_arid[5:4] = 2'd0; assign m_axi_hp0_araddr[48:40] = 9'd0;
    assign m_axi_hp1_arid[5:4] = 2'd0; assign m_axi_hp1_araddr[48:40] = 9'd0;
    assign m_axi_hp2_arid[5:4] = 2'd0; assign m_axi_hp2_araddr[48:40] = 9'd0;
    assign m_axi_hp3_arid[5:4] = 2'd0; assign m_axi_hp3_araddr[48:40] = 9'd0;

    // PL DDR4: the weight reader, KV reader and KV append writer meet the host window in one port
    wire [3:0] m_axi_pl_awid;
    wire [32:0] m_axi_pl_awaddr;
    wire [7:0] m_axi_pl_awlen;
    wire [2:0] m_axi_pl_awsize;
    wire [1:0] m_axi_pl_awburst;
    wire m_axi_pl_awlock;
    wire [3:0] m_axi_pl_awcache;
    wire [2:0] m_axi_pl_awprot;
    wire [3:0] m_axi_pl_awqos;
    wire m_axi_pl_awvalid;
    wire m_axi_pl_awready;
    wire [511:0] m_axi_pl_wdata;
    wire [63:0] m_axi_pl_wstrb;
    wire m_axi_pl_wlast;
    wire m_axi_pl_wvalid;
    wire m_axi_pl_wready;
    wire [3:0] m_axi_pl_bid;
    wire [1:0] m_axi_pl_bresp;
    wire m_axi_pl_bvalid;
    wire m_axi_pl_bready;
    wire [3:0] m_axi_pl_arid;
    wire [32:0] m_axi_pl_araddr;
    wire [7:0] m_axi_pl_arlen;
    wire [2:0] m_axi_pl_arsize;
    wire [1:0] m_axi_pl_arburst;
    wire m_axi_pl_arlock;
    wire [3:0] m_axi_pl_arcache;
    wire [2:0] m_axi_pl_arprot;
    wire [3:0] m_axi_pl_arqos;
    wire m_axi_pl_arvalid;
    wire m_axi_pl_arready;
    wire [3:0] m_axi_pl_rid;
    wire [511:0] m_axi_pl_rdata;
    wire [1:0] m_axi_pl_rresp;
    wire m_axi_pl_rlast;
    wire m_axi_pl_rvalid;
    wire m_axi_pl_rready;
    wire [3:0] m_axi_kv_arid;
    wire [32:0] m_axi_kv_araddr;
    wire [7:0] m_axi_kv_arlen;
    wire [2:0] m_axi_kv_arsize;
    wire [1:0] m_axi_kv_arburst;
    wire m_axi_kv_arlock;
    wire [3:0] m_axi_kv_arcache;
    wire [2:0] m_axi_kv_arprot;
    wire [3:0] m_axi_kv_arqos;
    wire m_axi_kv_arvalid;
    wire m_axi_kv_arready;
    wire [3:0] m_axi_kv_rid;
    wire [511:0] m_axi_kv_rdata;
    wire [1:0] m_axi_kv_rresp;
    wire m_axi_kv_rlast;
    wire m_axi_kv_rvalid;
    wire m_axi_kv_rready;
    assign m_axi_mig_awsize = 3'd6; assign m_axi_mig_awburst = 2'b01;
    assign m_axi_mig_arsize = 3'd6; assign m_axi_mig_arburst = 2'b01;
    wire [511:0] mig_rdata; wire [1:0] mig_rresp; wire mig_rlast;
    sllm_mig_port u_mig (
        .clk(clk), .rst_n(rst_n),
        .w_araddr(m_axi_pl_araddr), .w_arlen(m_axi_pl_arlen), .w_arvalid(m_axi_pl_arvalid), .w_arready(m_axi_pl_arready),
        .w_rvalid(m_axi_pl_rvalid), .w_rready(m_axi_pl_rready),
        .k_araddr(m_axi_kv_araddr), .k_arlen(m_axi_kv_arlen), .k_arvalid(m_axi_kv_arvalid), .k_arready(m_axi_kv_arready),
        .k_rvalid(m_axi_kv_rvalid), .k_rready(m_axi_kv_rready),
        .rdata(mig_rdata), .rresp(mig_rresp), .rlast(mig_rlast),
        .a_awaddr(m_axi_pl_awaddr), .a_awlen(m_axi_pl_awlen), .a_awvalid(m_axi_pl_awvalid), .a_awready(m_axi_pl_awready),
        .a_wdata(m_axi_pl_wdata), .a_wlast(m_axi_pl_wlast), .a_wvalid(m_axi_pl_wvalid), .a_wready(m_axi_pl_wready),
        .a_bresp(m_axi_pl_bresp), .a_bvalid(m_axi_pl_bvalid), .a_bready(m_axi_pl_bready),
        .h_awid(s_axi_host_awid), .h_awaddr(s_axi_host_awaddr), .h_awlen(s_axi_host_awlen), .h_awsize(s_axi_host_awsize),
        .h_awvalid(s_axi_host_awvalid), .h_awready(s_axi_host_awready),
        .h_wdata(s_axi_host_wdata), .h_wstrb(s_axi_host_wstrb), .h_wlast(s_axi_host_wlast), .h_wvalid(s_axi_host_wvalid), .h_wready(s_axi_host_wready),
        .h_bid(s_axi_host_bid), .h_bresp(s_axi_host_bresp), .h_bvalid(s_axi_host_bvalid), .h_bready(s_axi_host_bready),
        .h_arid(s_axi_host_arid), .h_araddr(s_axi_host_araddr), .h_arlen(s_axi_host_arlen), .h_arsize(s_axi_host_arsize),
        .h_arvalid(s_axi_host_arvalid), .h_arready(s_axi_host_arready),
        .h_rid(s_axi_host_rid), .h_rdata(s_axi_host_rdata), .h_rresp(s_axi_host_rresp), .h_rlast(s_axi_host_rlast),
        .h_rvalid(s_axi_host_rvalid), .h_rready(s_axi_host_rready),
        .m_arid(m_axi_mig_arid), .m_araddr(m_axi_mig_araddr), .m_arlen(m_axi_mig_arlen), .m_arvalid(m_axi_mig_arvalid), .m_arready(m_axi_mig_arready),
        .m_rid(m_axi_mig_rid), .m_rdata(m_axi_mig_rdata), .m_rresp(m_axi_mig_rresp), .m_rlast(m_axi_mig_rlast),
        .m_rvalid(m_axi_mig_rvalid), .m_rready(m_axi_mig_rready),
        .m_awid(m_axi_mig_awid), .m_awaddr(m_axi_mig_awaddr), .m_awlen(m_axi_mig_awlen), .m_awvalid(m_axi_mig_awvalid), .m_awready(m_axi_mig_awready),
        .m_wdata(m_axi_mig_wdata), .m_wstrb(m_axi_mig_wstrb), .m_wlast(m_axi_mig_wlast), .m_wvalid(m_axi_mig_wvalid), .m_wready(m_axi_mig_wready),
        .m_bid(m_axi_mig_bid), .m_bresp(m_axi_mig_bresp), .m_bvalid(m_axi_mig_bvalid), .m_bready(m_axi_mig_bready)
    );
    assign m_axi_pl_rdata = mig_rdata; assign m_axi_kv_rdata = mig_rdata;
    assign m_axi_pl_rresp = mig_rresp; assign m_axi_kv_rresp = mig_rresp;
    assign m_axi_pl_rlast = mig_rlast; assign m_axi_kv_rlast = mig_rlast;
    assign m_axi_pl_rid = 4'd0; assign m_axi_kv_rid = 4'd0; assign m_axi_pl_bid = 4'd0;

    // Attention-lane KV read master: a command (<= 1 KiB) is admitted only while the FIFO holds
    // credit for all of it, so the KV R channel never stalls the shared memory controller.
    wire         kv_rd_cmd_r, kv_rd_busy, kv_raw_v, kv_raw_r, err_kv_r;
    wire [511:0] kv_raw_d;
    wire [6:0]   kv_cmd_beats = s_axis_attn_kv_cmd_tdata[42:38];
    reg  [6:0]   kv_credit;
    wire         kv_cmd_fire = s_axis_attn_kv_cmd_tvalid && s_axis_attn_kv_cmd_tready;
    assign s_axis_attn_kv_cmd_tready = kv_rd_cmd_r && (kv_credit >= kv_cmd_beats);
    always @(posedge clk)
        if (!rst_n) kv_credit <= 7'd64;
        else kv_credit <= kv_credit - (kv_cmd_fire ? kv_cmd_beats : 7'd0) + (m_axis_attn_kv_tvalid && m_axis_attn_kv_tready);
    sllm_axi_rd_master #(.ADDR_W(33), .DATA_W(512), .BEAT_SHIFT(6)) u_kv_rd (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .cmd_valid(kv_cmd_fire), .cmd_ready(kv_rd_cmd_r),
        .cmd_addr({s_axis_attn_kv_cmd_tdata[63], s_axis_attn_kv_cmd_tdata[31:0]}), .cmd_bytes({1'b0, s_axis_attn_kv_cmd_tdata[62:32]}),
        .cfg_arlen_m1(8'd15), .cfg_max_out(5'd4), .cfg_arqos(4'd0),
        .m_axi_arid(m_axi_kv_arid), .m_axi_araddr(m_axi_kv_araddr), .m_axi_arlen(m_axi_kv_arlen),
        .m_axi_arsize(m_axi_kv_arsize), .m_axi_arburst(m_axi_kv_arburst), .m_axi_arlock(m_axi_kv_arlock),
        .m_axi_arcache(m_axi_kv_arcache), .m_axi_arprot(m_axi_kv_arprot), .m_axi_arqos(m_axi_kv_arqos),
        .m_axi_arvalid(m_axi_kv_arvalid), .m_axi_arready(m_axi_kv_arready),
        .m_axi_rid(m_axi_kv_rid), .m_axi_rdata(m_axi_kv_rdata), .m_axi_rresp(m_axi_kv_rresp),
        .m_axi_rlast(m_axi_kv_rlast), .m_axi_rvalid(m_axi_kv_rvalid), .m_axi_rready(m_axi_kv_rready),
        .m_tdata(kv_raw_d), .m_tvalid(kv_raw_v), .m_tready(kv_raw_r),
        .busy(kv_rd_busy), .ar_fire_pulse(), .r_fire_pulse(), .r_stall_pulse(), .err_sticky(err_kv_r)
    );
    sllm_bram_fifo #(.DATA_W(512), .DEPTH_LOG2(6)) u_kv_fifo (
        .clk(clk), .rst_n(rst_n), .flush(1'b0),
        .s_tdata(kv_raw_d), .s_tvalid(kv_raw_v), .s_tready(kv_raw_r),
        .m_tdata(m_axis_attn_kv_tdata), .m_tvalid(m_axis_attn_kv_tvalid), .m_tready(m_axis_attn_kv_tready), .count()
    );

    // PL DDR4 Native 512-bit Read Master + 256-entry FIFO (ZERO 4:1 SmartConnect contention!)
    reg          pl_rd_cmd_v;
    wire         pl_rd_cmd_r;
    reg  [32:0]  pl_rd_cmd_a;
    reg  [31:0]  pl_rd_cmd_b;
    wire [511:0] pl_raw_d, pl_fifo_d;
    wire         pl_raw_v, pl_raw_r, pl_fifo_v, pl_fifo_r;
    wire [8:0]   pl_fifo_cnt;
    wire         pl_rd_busy, ar_pl_p, r_pl_p, st_pl_p, err_pl_r, err_pl_w;
    reg          pl_fifo_flush;

    sllm_axi_rd_master #(.ADDR_W(33), .DATA_W(512), .BEAT_SHIFT(6)) u_pl_rd (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .cmd_valid(pl_rd_cmd_v), .cmd_ready(pl_rd_cmd_r), .cmd_addr(pl_rd_cmd_a), .cmd_bytes(pl_rd_cmd_b),
        .cfg_arlen_m1(reg_pl_arlen_m1), .cfg_max_out(reg_pl_max_out), .cfg_arqos(reg_pl_arqos),
        .m_axi_arid(m_axi_pl_arid), .m_axi_araddr(m_axi_pl_araddr), .m_axi_arlen(m_axi_pl_arlen),
        .m_axi_arsize(m_axi_pl_arsize), .m_axi_arburst(m_axi_pl_arburst), .m_axi_arlock(m_axi_pl_arlock),
        .m_axi_arcache(m_axi_pl_arcache), .m_axi_arprot(m_axi_pl_arprot), .m_axi_arqos(m_axi_pl_arqos),
        .m_axi_arvalid(m_axi_pl_arvalid), .m_axi_arready(m_axi_pl_arready),
        .m_axi_rid(m_axi_pl_rid), .m_axi_rdata(m_axi_pl_rdata), .m_axi_rresp(m_axi_pl_rresp),
        .m_axi_rlast(m_axi_pl_rlast), .m_axi_rvalid(m_axi_pl_rvalid), .m_axi_rready(m_axi_pl_rready),
        .m_tdata(pl_raw_d), .m_tvalid(pl_raw_v), .m_tready(pl_raw_r),
        .busy(pl_rd_busy), .ar_fire_pulse(ar_pl_p), .r_fire_pulse(r_pl_p), .r_stall_pulse(st_pl_p), .err_sticky(err_pl_r)
    );
    sllm_bram_fifo #(.DATA_W(512), .DEPTH_LOG2(8)) u_pl_fifo (
        .clk(clk), .rst_n(rst_n), .flush(pl_fifo_flush),
        .s_tdata(pl_raw_d), .s_tvalid(pl_raw_v), .s_tready(pl_raw_r),
        .m_tdata(pl_fifo_d), .m_tvalid(pl_fifo_v), .m_tready(pl_fifo_r), .count(pl_fifo_cnt)
    );

    // PL 512-bit write master: the attention lane's KV append records
    wire         pl_wr_tready, pl_wr_busy;
    assign s_axis_attn_app_cmd_tready = !pl_wr_busy;
    assign s_axis_attn_app_tready     = pl_wr_tready;
    sllm_axi_wr_master #(.ADDR_W(33), .DATA_W(512), .BEAT_SHIFT(6)) u_pl_wr (
        .clk(clk), .rst_n(rst_n), .clear_err(clear_err_pulse),
        .start(s_axis_attn_app_cmd_tvalid && !pl_wr_busy), .start_addr({s_axis_attn_app_cmd_tdata[63], s_axis_attn_app_cmd_tdata[31:0]}),
        .start_beats(s_axis_attn_app_cmd_tdata[47:32]),
        .s_tdata(s_axis_attn_app_tdata), .s_tvalid(s_axis_attn_app_tvalid), .s_tready(pl_wr_tready),
        .m_axi_awid(m_axi_pl_awid), .m_axi_awaddr(m_axi_pl_awaddr), .m_axi_awlen(m_axi_pl_awlen),
        .m_axi_awsize(m_axi_pl_awsize), .m_axi_awburst(m_axi_pl_awburst), .m_axi_awlock(m_axi_pl_awlock),
        .m_axi_awcache(m_axi_pl_awcache), .m_axi_awprot(m_axi_pl_awprot), .m_axi_awqos(m_axi_pl_awqos),
        .m_axi_awvalid(m_axi_pl_awvalid), .m_axi_awready(m_axi_pl_awready),
        .m_axi_wdata(m_axi_pl_wdata), .m_axi_wstrb(m_axi_pl_wstrb), .m_axi_wlast(m_axi_pl_wlast),
        .m_axi_wvalid(m_axi_pl_wvalid), .m_axi_wready(m_axi_pl_wready),
        .m_axi_bid(m_axi_pl_bid), .m_axi_bresp(m_axi_pl_bresp), .m_axi_bvalid(m_axi_pl_bvalid),
        .m_axi_bready(m_axi_pl_bready),
        .busy(pl_wr_busy), .err_sticky(err_pl_w)
    );

    // ------------------------------------------------------------------------
    // 2 x 512-bit W4-g128 Super-Block Demuxers + Zero-DSP BRAM B-Replay
    // ------------------------------------------------------------------------
    reg        demux_ps_reset, demux_pl_reset;
    reg        gemv_ps_active, gemv_pl_active;
    reg        bench_active;
    wire       demux_ps_r, demux_pl_r;
    reg  [9:0] demux_num_chunks;
    reg  [3:0] demux_eff_batch;

    sllm_w4_demux_512 u_demux_ps (
        .clk(clk), .rst_n(rst_n), .op_reset(demux_ps_reset), .op_active(gemv_ps_active),
        .cfg_num_chunks(demux_num_chunks), .cfg_eff_batch(demux_eff_batch),
        .s_tdata(ps_col_tdata), .s_tvalid(ps_col_tvalid && gemv_ps_active), .s_tready(demux_ps_r),
        .m_wl_tdata(m_axis_gemv_ps_w_lo_tdata),  .m_wl_tvalid(m_axis_gemv_ps_w_lo_tvalid),  .m_wl_tready(m_axis_gemv_ps_w_lo_tready),
        .m_wh_tdata(m_axis_gemv_ps_w_hi_tdata),  .m_wh_tvalid(m_axis_gemv_ps_w_hi_tvalid),  .m_wh_tready(m_axis_gemv_ps_w_hi_tready),
        .m_sc_tdata(m_axis_gemv_ps_scale_tdata), .m_sc_tvalid(m_axis_gemv_ps_scale_tvalid), .m_sc_tready(m_axis_gemv_ps_scale_tready)
    );
    sllm_w4_demux_512 u_demux_pl (
        .clk(clk), .rst_n(rst_n), .op_reset(demux_pl_reset), .op_active(gemv_pl_active),
        .cfg_num_chunks(demux_num_chunks), .cfg_eff_batch(demux_eff_batch),
        .s_tdata(pl_fifo_d), .s_tvalid(pl_fifo_v && gemv_pl_active), .s_tready(demux_pl_r),
        .m_wl_tdata(m_axis_gemv_pl_w_lo_tdata),  .m_wl_tvalid(m_axis_gemv_pl_w_lo_tvalid),  .m_wl_tready(m_axis_gemv_pl_w_lo_tready),
        .m_wh_tdata(m_axis_gemv_pl_w_hi_tdata),  .m_wh_tvalid(m_axis_gemv_pl_w_hi_tvalid),  .m_wh_tready(m_axis_gemv_pl_w_hi_tready),
        .m_sc_tdata(m_axis_gemv_pl_scale_tdata), .m_sc_tvalid(m_axis_gemv_pl_scale_tvalid), .m_sc_tready(m_axis_gemv_pl_scale_tready)
    );

    // PL FIFO consumer mux (GEMV Core 1 vs BW_BENCH)
    assign ps_col_tready = bench_active ? 1'b1 : (gemv_ps_active ? demux_ps_r : 1'b0);
    assign pl_fifo_r     = bench_active ? 1'b1 : (gemv_pl_active ? demux_pl_r : 1'b0);

    // ------------------------------------------------------------------------
    // Master Sequencer FSM & Descriptor Execution
    // ------------------------------------------------------------------------
    localparam [4:0]
        S_IDLE        = 5'd0,
        S_FETCH       = 5'd1,
        S_DECODE      = 5'd2,
        S_COPY_IO     = 5'd3,
        S_LOAD_ACT    = 5'd4,
        S_GEMV_RUN    = 5'd5,
        S_VEC_NORM    = 5'd7,
        S_BW_BENCH    = 5'd9,
        S_NEXT        = 5'd10,
        S_GEMV_SWING  = 5'd11;

    (* max_fanout = 64 *) reg [4:0] fsm;
    reg [10:0] pc;
    reg [3:0]  fetch_idx;
    reg [31:0] dw  [0:7];

    // Double-Ended Hardware Work-Stealing ("Swing Band") State (<100 LUTs, 0 DSP, 0 BRAM!)
    reg [9:0]  sw_head, sw_tail;
    reg [9:0]  sw_ps_claimed, sw_pl_claimed;
    reg [9:0]  sw_ps_cap, sw_pl_cap;
    reg        sw_ps_busy, sw_pl_busy;
    reg        sw_ps_out_done, sw_pl_out_done;
    reg [39:0] sw_ps_addr;
    reg [32:0] sw_pl_addr;
    reg [14:0] sw_ps_uram_next, sw_pl_uram_next;
    reg [31:0] sw_ps_row_base, sw_pl_row_base;
    reg [31:0] sw_ps_row_cur, sw_pl_row_cur;

    wire [9:0]  gemv_num_chunks = {dw[1][10:3], 2'b00};
    wire [3:0]  gemv_raw_batch  = {1'b0, dw[1][14:12]} + 4'd1;
    wire [3:0]  gemv_eff_batch  = ((gemv_num_chunks > 10'd256) && (gemv_raw_batch > 4'd4)) ? 4'd4 : gemv_raw_batch;
    wire [10:0] sw_tile_rq      = dw[0][27:17];
    wire [14:0] sw_tile_beats   = dw[6][30:16];
    wire [31:0] sw_tile_rows    = {19'd0, sw_tile_rq, 2'b00};

    wire [3:0]  cur_op     = dw[0][3:0];
    wire [11:0] cur_flags  = dw[0][15:4];
    wire [7:0]  ps_hi_ext  = cur_flags[7] ? 8'h08 : 8'h00; // 0=>DDR_LOW (0x0), 1=>DDR_HIGH (0x8_0000_0000)

    // Auxiliary 128b->64b unpacker for HP3 aux reads (COPY_IO / NORM gamma)
    reg         aux_half_v;
    reg  [63:0] aux_half_d;
    reg         aux_128_need;
    wire [63:0] aux_64_d = aux_half_v ? aux_half_d : p3_d[63:0];
    wire        aux_64_v = aux_half_v || aux_ps_v;
    wire        aux_64_pop;
    assign aux_ps_tready = aux_128_need && !aux_half_v && aux_64_pop;

    // Sub-state registers
    reg [15:0] op_cnt0, op_cnt1, op_exp0, op_exp1;
    reg [14:0] wr_off0, wr_off1;
    reg [11:0] io_ptr;
    reg        ps_out_done, pl_out_done;

    // lm_head ARGMAX / TOPK64: both cores' results go to the attention lane's merge (sllm_ctl)
    reg [15:0] reg_pos; // decode position: the attention lane's KV length and append slot

    // Attention lane: descriptors pending in sllm_ctl, and whether it owns URAM reader A
    reg  [7:0] attn_pend;
    reg        ra_lane;
    wire       attn_idle = (attn_pend == 8'd0) && !m_axis_attn_desc_tvalid;
    assign s_axis_attn_done_tready   = 1'b1;
    assign s_axis_attn_uram_w_tready = 1'b1;
    always @(posedge clk)
        if (!rst_n) attn_pend <= 8'd0;
        else attn_pend <= attn_pend + (m_axis_attn_desc_tvalid && m_axis_attn_desc_tready) - s_axis_attn_done_tvalid;

    // Stream routing to Siderix kernels
    wire is_load_act   = (fsm == S_LOAD_ACT);
    wire is_vec_norm   = (fsm == S_VEC_NORM);
    wire is_gemv_run   = (fsm == S_GEMV_RUN);
    wire is_gemv_swing = (fsm == S_GEMV_SWING);
    wire load_both     = is_load_act && (cur_flags[1:0] == 2'b11) && !cur_flags[6];
    wire norm_tee_ps   = is_vec_norm && cur_flags[8];
    wire norm_tee_pl   = is_vec_norm && cur_flags[9];

    // Core 0 & Core 1 activation stream routing (OP_GEMV_LOAD_ACT or zero-copy OP_VEC_NORM tee!)
    assign m_axis_gemv_ps_act_tdata  = is_vec_norm ? s_axis_norm_out_tdata : ra_tdata;
    assign m_axis_gemv_ps_act_tvalid =
        (is_load_act && cur_flags[0] && ra_tvalid && (!load_both || m_axis_gemv_pl_act_tready)) ||
        (norm_tee_ps && s_axis_norm_out_tvalid && (!norm_tee_pl || m_axis_gemv_pl_act_tready));
    assign m_axis_gemv_pl_act_tdata  = is_vec_norm ? s_axis_norm_out_tdata : (cur_flags[6] ? rb_tdata : ra_tdata);
    assign m_axis_gemv_pl_act_tvalid =
        (is_load_act && cur_flags[1] && (cur_flags[6] ? rb_tvalid : (ra_tvalid && (!load_both || m_axis_gemv_ps_act_tready)))) ||
        (norm_tee_pl && s_axis_norm_out_tvalid && (!norm_tee_ps || m_axis_gemv_ps_act_tready));

    // vec_norm stream routing
    assign m_axis_norm_a_tdata  = ra_tdata;
    assign m_axis_norm_a_tvalid = is_vec_norm && ra_tvalid;
    assign m_axis_norm_b_tdata  = cur_flags[6] ? aux_64_d : rb_tdata;
    assign m_axis_norm_b_tvalid = is_vec_norm && (cur_flags[6] ? aux_64_v : rb_tvalid);

    // gqa QKV stream routing (URAM reader A while the attention lane owns it)
    assign m_axis_gqa_qkv_tdata  = ra_tdata;
    assign m_axis_gqa_qkv_tvalid = ra_lane && ra_tvalid;
    assign s_axis_attn_ra_cmd_tready = !ra_active && !ra_start && (fsm != S_DECODE);

    // URAM reader ready muxes
    assign ra_tready = ra_lane ? m_axis_gqa_qkv_tready :
                       (fsm == S_COPY_IO && cur_flags[0]) ? 1'b1 :
                       (is_load_act && load_both) ? (m_axis_gemv_ps_act_tready && m_axis_gemv_pl_act_tready) :
                       (is_load_act && cur_flags[0]) ? m_axis_gemv_ps_act_tready :
                       (is_load_act && cur_flags[1] && !cur_flags[6]) ? m_axis_gemv_pl_act_tready :
                       is_vec_norm ? m_axis_norm_a_tready : 1'b0;

    assign rb_tready = (is_load_act && cur_flags[1] && cur_flags[6]) ? m_axis_gemv_pl_act_tready :
                       (is_vec_norm && !cur_flags[6]) ? m_axis_norm_b_tready : 1'b0;

    assign aux_64_pop = (fsm == S_COPY_IO && cur_flags[1]) ? 1'b1 :
                        (is_vec_norm && cur_flags[6]) ? m_axis_norm_b_tready : 1'b0;

    // Kernel output ready signals
    wire [2:0] gemv_subop = dw[1][2:0];
    wire       gemv_is_proj   = (gemv_subop == 3'd1);
    wire       gemv_is_argmax = (gemv_subop == 3'd3);
    wire       gemv_is_topk   = (gemv_subop == 3'd4);
    // Descriptors for the attention lane: GQA, and lm_head ARGMAX / TOPK64 (their merge)
    wire       to_lane = (cur_op == OP_GQA_ROPE) ||
                         (((cur_op == OP_GEMV_RUN) || (cur_op == OP_GEMV_SWING)) && (gemv_is_argmax || gemv_is_topk));

    wire run_same_bank = is_gemv_run && gemv_is_proj && (cur_flags[3:2] == cur_flags[5:4]);
    // ARGMAX / TOPK64 results to the merge: GEMV_RUN sends all PS results first, SWING arbitrates
    wire res_on = (is_gemv_run && (gemv_is_argmax || gemv_is_topk)) || (is_gemv_swing && gemv_is_argmax);
    wire res_pl = is_gemv_run ? ps_out_done : !s_axis_gemv_ps_out_tvalid;
    assign m_axis_attn_res_tvalid = res_on && (res_pl ? s_axis_gemv_pl_out_tvalid : s_axis_gemv_ps_out_tvalid);
    assign m_axis_attn_res_tdata  = res_pl
        ? {32'd1, s_axis_gemv_pl_out_tdata[63:32], s_axis_gemv_pl_out_tdata[31:0] + (is_gemv_swing ? sw_pl_row_cur : 32'd0)}
        : {32'd0, s_axis_gemv_ps_out_tdata[63:32], s_axis_gemv_ps_out_tdata[31:0] + (is_gemv_swing ? sw_ps_row_cur : 32'd0)};
    assign s_axis_gemv_ps_out_tready = res_on ? (!res_pl && m_axis_attn_res_tready) : ((is_gemv_run || is_gemv_swing) && gemv_is_proj);
    assign s_axis_gemv_pl_out_tready = res_on ? (res_pl && m_axis_attn_res_tready) :
        (is_gemv_swing && gemv_is_proj) ? !s_axis_gemv_ps_out_tvalid :
        (is_gemv_run && gemv_is_proj && (!run_same_bank || !s_axis_gemv_ps_out_tvalid));
    assign s_axis_norm_out_tready = is_vec_norm && (!norm_tee_ps || m_axis_gemv_ps_act_tready) && (!norm_tee_pl || m_axis_gemv_pl_act_tready);

    // ------------------------------------------------------------------------
    // AXI4-Lite Control Plane (CSR + IO_BRAM @ 0x08000 + DESC_BRAM @ 0x10000)
    // ------------------------------------------------------------------------
    reg        aw_hold, w_hold;
    reg [16:0] aw_addr_r;
    reg [31:0] w_data_r;
    reg        host_start_pulse;

    assign s_axi_ctrl_awready = !aw_hold && !s_axi_ctrl_bvalid;
    assign s_axi_ctrl_wready  = !w_hold  && !s_axi_ctrl_bvalid;
    assign s_axi_ctrl_bresp   = 2'b00;
    assign s_axi_ctrl_arready = !s_axi_ctrl_rvalid;
    assign s_axi_ctrl_rresp   = 2'b00;

    wire axi_wr_fire = (aw_hold || s_axi_ctrl_awvalid) && (w_hold || s_axi_ctrl_wvalid) && !s_axi_ctrl_bvalid;
    wire [16:0] wr_a = aw_hold ? aw_addr_r : s_axi_ctrl_awaddr;
    wire [31:0] wr_d = w_hold  ? w_data_r  : s_axi_ctrl_wdata;

    // IO_BRAM dual access: single clean SDP RAMB36 pair (4096x32b x 2 = 8 RAMB36, 0 LUTRAM!)
    reg        io_fab_we;
    reg [11:0] io_fab_wa;
    reg [63:0] io_fab_wd;
    reg [11:0] io_fab_ra;
    wire       io_host_we_lo = axi_wr_fire && !wr_a[16] && wr_a[15] && !wr_a[2];
    wire       io_host_we_hi = axi_wr_fire && !wr_a[16] && wr_a[15] &&  wr_a[2];
    wire       io_mem_we_lo  = io_host_we_lo || io_fab_we;
    wire       io_mem_we_hi  = io_host_we_hi || io_fab_we;
    wire [11:0] io_mem_wa    = (io_host_we_lo || io_host_we_hi) ? wr_a[14:3] : io_fab_wa;
    wire [31:0] io_mem_wd_lo = io_host_we_lo ? wr_d : io_fab_wd[31:0];
    wire [31:0] io_mem_wd_hi = io_host_we_hi ? wr_d : io_fab_wd[63:32];
    reg  [31:0] io_mem_rd_lo, io_mem_rd_hi;
    wire [63:0] io_rd_q      = {io_mem_rd_hi, io_mem_rd_lo};
    wire        io_fab_re    = (fsm == S_COPY_IO) && !cur_flags[1] && !cur_flags[0] && (op_cnt0 < op_exp0);
    wire        io_mem_re    = io_fab_re || (s_axi_ctrl_arvalid && s_axi_ctrl_arready);
    wire [11:0] io_mem_ra    = io_fab_re ? io_ptr : s_axi_ctrl_araddr[14:3];

    always @(posedge clk) begin
        if (io_mem_we_lo) io_bram_lo[io_mem_wa] <= io_mem_wd_lo;
        if (io_mem_we_hi) io_bram_hi[io_mem_wa] <= io_mem_wd_hi;
        if (io_mem_re) begin
            io_mem_rd_lo <= io_bram_lo[io_mem_ra];
            io_mem_rd_hi <= io_bram_hi[io_mem_ra];
        end
    end

    // Hardware telemetry counters
    always @(posedge clk) begin
        if (!rst_n) begin
            reg_cycles       <= 64'd0;
            reg_ps_ar_cnt    <= 32'd0;
            reg_ps_r_cnt     <= 32'd0;
            reg_ps_stall_cnt <= 32'd0;
            reg_pl_ar_cnt    <= 32'd0;
            reg_pl_r_cnt     <= 32'd0;
            reg_pl_stall_cnt <= 32'd0;
            reg_bench_csum   <= 64'd0;
        end else if (host_start_pulse) begin
            reg_cycles       <= 64'd0;
            reg_ps_ar_cnt    <= 32'd0;
            reg_ps_r_cnt     <= 32'd0;
            reg_ps_stall_cnt <= 32'd0;
            reg_pl_ar_cnt    <= 32'd0;
            reg_pl_r_cnt     <= 32'd0;
            reg_pl_stall_cnt <= 32'd0;
            reg_bench_csum   <= 64'd0;
        end else if (reg_busy) begin
            reg_cycles <= reg_cycles + 64'd1;
            reg_ps_ar_cnt    <= reg_ps_ar_cnt    + {30'd0, ar0_p} + {30'd0, ar1_p} + {30'd0, ar2_p} + {30'd0, ar3_p};
            reg_ps_r_cnt     <= reg_ps_r_cnt     + {30'd0, r0_p}  + {30'd0, r1_p}  + {30'd0, r2_p}  + {30'd0, r3_p};
            reg_ps_stall_cnt <= reg_ps_stall_cnt + {30'd0, st0_p} + {30'd0, st1_p} + {30'd0, st2_p} + {30'd0, st3_p};
            if (ar_pl_p) reg_pl_ar_cnt    <= reg_pl_ar_cnt    + 32'd1;
            if (r_pl_p)  reg_pl_r_cnt     <= reg_pl_r_cnt     + 32'd1;
            if (st_pl_p) reg_pl_stall_cnt <= reg_pl_stall_cnt + 32'd1;
            if (bench_active) begin
                reg_bench_csum <= reg_bench_csum
                    ^ ((ps_col_tvalid && ps_col_tready)
                        ? (ps_col_tdata[63:0] ^ ps_col_tdata[191:128] ^
                           ps_col_tdata[319:256] ^ ps_col_tdata[447:384])
                        : 64'd0)
                    ^ ((pl_fifo_v && pl_fifo_r)
                        ? (pl_fifo_d[63:0] ^ pl_fifo_d[319:256])
                        : 64'd0);
            end
        end
    end

    // AXI4-Lite Read/Write & CSR logic
    wire ps_err_any = err_hp0 | err_hp1 | err_hp2 | err_hp3_r;
    wire pl_err_any = err_pl_r | err_pl_w | err_kv_r;

    reg [16:0] ar_addr_d;
    reg        ar_pending;

    always @(posedge clk) begin
        if (!rst_n) begin
            aw_hold           <= 1'b0;
            w_hold            <= 1'b0;
            s_axi_ctrl_bvalid <= 1'b0;
            s_axi_ctrl_rvalid <= 1'b0;
            s_axi_ctrl_rdata  <= 32'd0;
            ar_pending        <= 1'b0;
            ar_addr_d         <= 17'd0;
            host_start_pulse  <= 1'b0;
            clear_err_pulse   <= 1'b0;
            reg_desc_count    <= 16'd0;
            reg_ps_btt_log2   <= 5'd14; // 16 KiB Hummingbird sweet spot!
            reg_ps_arlen_m1   <= 8'd15; // 16-beat AFI burst (swept vs 63/255!)
            reg_ps_max_out    <= 5'd8;
            reg_ps_arqos      <= 4'd0;
            reg_pl_arlen_m1   <= 8'd63; // 4 KiB on 512b MIG!
            reg_pl_max_out    <= 5'd8;
            reg_pl_arqos      <= 4'd0;
        end else begin
            host_start_pulse <= 1'b0;
            clear_err_pulse  <= 1'b0;

            if (s_axi_ctrl_bvalid && s_axi_ctrl_bready) s_axi_ctrl_bvalid <= 1'b0;
            if (s_axi_ctrl_rvalid && s_axi_ctrl_rready) s_axi_ctrl_rvalid <= 1'b0;

            if (s_axi_ctrl_awvalid && s_axi_ctrl_awready && !axi_wr_fire) begin
                aw_hold <= 1'b1; aw_addr_r <= s_axi_ctrl_awaddr;
            end
            if (s_axi_ctrl_wvalid && s_axi_ctrl_wready && !axi_wr_fire) begin
                w_hold <= 1'b1; w_data_r <= s_axi_ctrl_wdata;
            end

            if (axi_wr_fire) begin
                aw_hold <= 1'b0;
                w_hold  <= 1'b0;
                s_axi_ctrl_bvalid <= 1'b1;
                if (wr_a[16]) begin
                    // DESC_BRAM @ 0x10000..0x1FFFF
                    desc_bram[wr_a[15:2]] <= wr_d;
                end else if (wr_a[15]) begin
                    // IO_BRAM @ 0x08000..0x0FFFF handled by dedicated SDP RAMB36 block above
                end else begin
                    case (wr_a[7:2])
                        6'h00: begin
                            if (wr_d[0] && !reg_busy) host_start_pulse <= 1'b1;
                            if (wr_d[3]) clear_err_pulse <= 1'b1;
                        end
                        6'h04: reg_desc_count  <= wr_d[15:0];
                        6'h07: begin
                            reg_ps_btt_log2 <= wr_d[4:0];
                            reg_ps_arlen_m1 <= wr_d[15:8];
                            reg_ps_max_out  <= wr_d[20:16];
                            reg_ps_arqos    <= wr_d[27:24];
                        end
                        6'h15: reg_pos <= wr_d[15:0];
                        6'h08: begin
                            reg_pl_arlen_m1 <= wr_d[7:0];
                            reg_pl_max_out  <= wr_d[12:8];
                            reg_pl_arqos    <= wr_d[19:16];
                        end
                        default: ;
                    endcase
                end
            end

            // Host read (1-cycle BRAM read for IO_BRAM via shared SDP port)
            if (s_axi_ctrl_arvalid && s_axi_ctrl_arready) begin
                ar_addr_d  <= s_axi_ctrl_araddr;
                ar_pending <= 1'b1;
            end else if (ar_pending) begin
                ar_pending        <= 1'b0;
                s_axi_ctrl_rvalid <= 1'b1;
                if (ar_addr_d[15] && !ar_addr_d[16]) begin
                    s_axi_ctrl_rdata <= ar_addr_d[2] ? io_rd_q[63:32] : io_rd_q[31:0];
                end else begin
                    case (ar_addr_d[7:2])
                        6'h00: s_axi_ctrl_rdata <= {29'd0, !reg_busy, reg_done, reg_busy};
                        6'h01: s_axi_ctrl_rdata <= {27'd0, ddr4_calib_sync, pl_err_any, ps_err_any, reg_done, reg_busy};
                        6'h02: s_axi_ctrl_rdata <= SLLM_VERSION;
                        6'h03: s_axi_ctrl_rdata <= SLLM_CAPS;
                        6'h04: s_axi_ctrl_rdata <= {16'd0, reg_desc_count};
                        6'h05: s_axi_ctrl_rdata <= reg_cycles[31:0];
                        6'h06: s_axi_ctrl_rdata <= reg_cycles[63:32];
                        6'h07: s_axi_ctrl_rdata <= {4'd0, reg_ps_arqos, 3'd0, reg_ps_max_out, reg_ps_arlen_m1, 3'd0, reg_ps_btt_log2};
                        6'h08: s_axi_ctrl_rdata <= {12'd0, reg_pl_arqos, 3'd0, reg_pl_max_out, reg_pl_arlen_m1};
                        6'h09: s_axi_ctrl_rdata <= reg_ps_ar_cnt;
                        6'h0A: s_axi_ctrl_rdata <= reg_ps_r_cnt;
                        6'h0B: s_axi_ctrl_rdata <= reg_ps_stall_cnt;
                        6'h0C: s_axi_ctrl_rdata <= reg_pl_ar_cnt;
                        6'h0D: s_axi_ctrl_rdata <= reg_pl_r_cnt;
                        6'h0E: s_axi_ctrl_rdata <= reg_pl_stall_cnt;
                        6'h0F: s_axi_ctrl_rdata <= reg_bench_csum[31:0];
                        6'h10: s_axi_ctrl_rdata <= reg_bench_csum[63:32];
                        6'h11: s_axi_ctrl_rdata <= {16'd0, fsm, pc};
                        6'h12: s_axi_ctrl_rdata <= reg_swing_stats;
                        6'h13: s_axi_ctrl_rdata <= reg_swing_total_ps;
                        6'h14: s_axi_ctrl_rdata <= reg_swing_total_pl;
                        default: s_axi_ctrl_rdata <= 32'd0;
                    endcase
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // URAM Bank Read/Write Port Arbitration (Combinational Routing)
    // ------------------------------------------------------------------------
    integer bi;
    reg        fab_u_we0, fab_u_we1;
    reg [1:0]  fab_u_bk0, fab_u_bk1;
    reg [14:0] fab_u_wa0, fab_u_wa1;
    reg [63:0] fab_u_wd0, fab_u_wd1;

    always @(*) begin
        for (bi = 0; bi < 4; bi = bi + 1) begin
            u_re[bi] = 1'b0;
            u_ra[bi] = 15'd0;
            u_we[bi] = 1'b0;
            u_wa[bi] = 15'd0;
            u_wd[bi] = 64'd0;
        end
        if (ra_re) begin
            u_re[ra_bank] = 1'b1;
            u_ra[ra_bank] = ra_addr;
        end
        if (rb_re) begin
            u_re[rb_bank] = 1'b1;
            u_ra[rb_bank] = rb_addr;
        end
        if (fab_u_we0) begin
            u_we[fab_u_bk0] = 1'b1;
            u_wa[fab_u_bk0] = fab_u_wa0;
            u_wd[fab_u_bk0] = fab_u_wd0;
        end
        if (fab_u_we1) begin
            u_we[fab_u_bk1] = 1'b1;
            u_wa[fab_u_bk1] = fab_u_wa1;
            u_wd[fab_u_bk1] = fab_u_wd1;
        end
        if (s_axis_attn_uram_w_tvalid) begin
            u_we[s_axis_attn_uram_w_tdata[80:79]] = 1'b1;
            u_wa[s_axis_attn_uram_w_tdata[80:79]] = s_axis_attn_uram_w_tdata[78:64];
            u_wd[s_axis_attn_uram_w_tdata[80:79]] = s_axis_attn_uram_w_tdata[63:0];
        end
    end
    // synthesis translate_off
    // The plan generator keeps main-lane ops off the lane's banks and reader A until a WAIT.
    always @(posedge clk) if (rst_n) begin
        if (s_axis_attn_uram_w_tvalid && ((fab_u_we0 && fab_u_bk0 == s_axis_attn_uram_w_tdata[80:79]) ||
                                          (fab_u_we1 && fab_u_bk1 == s_axis_attn_uram_w_tdata[80:79])))
            $fatal(1, "URAM write-port collision with the attention lane");
        if (ra_lane && (fsm == S_LOAD_ACT || fsm == S_VEC_NORM || fsm == S_COPY_IO))
            $fatal(1, "URAM reader A used by the main lane while the attention lane owns it");
    end
    // synthesis translate_on

    // ------------------------------------------------------------------------
    // Main Micro-Op Execution FSM
    // ------------------------------------------------------------------------
    reg [31:0] desc_rd_q, desc_rd_q2;
    reg        copy_io_pipe;
    reg [14:0] copy_io_wa;

    always @(posedge clk) begin
        if (!rst_n) begin
            fsm          <= S_IDLE;
            reg_busy     <= 1'b0;
            reg_done     <= 1'b0;
            pc           <= 11'd0;
            fetch_idx    <= 4'd0;
            desc_rd_q    <= 32'd0;
            desc_rd_q2   <= 32'd0;
            ra_start     <= 1'b0; rb_start <= 1'b0;
            ps_col_start <= 1'b0; ps_col_disjoint <= 1'b0;
            hp3_aux_mode <= 1'b0;
            aux_ps_rd_v  <= 1'b0;
            aux_half_v   <= 1'b0;
            aux_128_need <= 1'b0;
            pl_rd_cmd_v  <= 1'b0; pl_fifo_flush <= 1'b0;
            demux_ps_reset <= 1'b1; demux_pl_reset <= 1'b1;
            demux_num_chunks <= 10'd4; demux_eff_batch <= 4'd1;
            gemv_ps_active <= 1'b0; gemv_pl_active <= 1'b0;
            bench_active <= 1'b0;
            fab_u_we0    <= 1'b0; fab_u_we1 <= 1'b0;
            io_fab_we    <= 1'b0;
            m_axis_gemv_ps_cmd_tvalid <= 1'b0;
            m_axis_gemv_pl_cmd_tvalid <= 1'b0;
            m_axis_norm_cmd_tvalid    <= 1'b0;
            m_axis_attn_desc_tvalid   <= 1'b0;
            ra_lane      <= 1'b0;
            copy_io_pipe <= 1'b0;
            sw_head      <= 10'd0; sw_tail <= 10'd0;
            sw_ps_claimed <= 10'd0; sw_pl_claimed <= 10'd0;
            sw_ps_cap    <= 10'd0; sw_pl_cap <= 10'd0;
            sw_ps_busy   <= 1'b0; sw_pl_busy <= 1'b0;
            sw_ps_out_done <= 1'b0; sw_pl_out_done <= 1'b0;
            sw_ps_addr   <= 40'd0; sw_pl_addr <= 33'd0;
            sw_ps_uram_next <= 15'd0; sw_pl_uram_next <= 15'd0;
            sw_ps_row_base <= 32'd0; sw_pl_row_base <= 32'd0;
            sw_ps_row_cur <= 32'd0; sw_pl_row_cur <= 32'd0;
            reg_swing_stats    <= 32'd0;
            reg_swing_total_ps <= 32'd0;
            reg_swing_total_pl <= 32'd0;
        end else begin
            // Clear 1-cycle strobes
            ra_start     <= 1'b0; rb_start <= 1'b0;
            ps_col_start <= 1'b0;
            pl_fifo_flush <= 1'b0;
            demux_ps_reset <= 1'b0; demux_pl_reset <= 1'b0;
            fab_u_we0    <= 1'b0; fab_u_we1 <= 1'b0;
            io_fab_we    <= 1'b0;

            if (m_axis_gemv_ps_cmd_tvalid && m_axis_gemv_ps_cmd_tready) m_axis_gemv_ps_cmd_tvalid <= 1'b0;
            if (m_axis_gemv_pl_cmd_tvalid && m_axis_gemv_pl_cmd_tready) m_axis_gemv_pl_cmd_tvalid <= 1'b0;
            if (m_axis_norm_cmd_tvalid    && m_axis_norm_cmd_tready)    m_axis_norm_cmd_tvalid    <= 1'b0;
            if (m_axis_attn_desc_tvalid   && m_axis_attn_desc_tready)   m_axis_attn_desc_tvalid   <= 1'b0;
            if (s_axis_attn_ra_cmd_tvalid && s_axis_attn_ra_cmd_tready) begin
                ra_bank  <= s_axis_attn_ra_cmd_tdata[16:15];
                ra_off   <= s_axis_attn_ra_cmd_tdata[14:0];
                ra_cnt   <= s_axis_attn_ra_cmd_tdata[47:32];
                ra_start <= 1'b1;
                ra_lane  <= 1'b1;
            end else if (!ra_active && !ra_start) begin
                ra_lane  <= 1'b0;
            end
            if (aux_ps_rd_v && aux_ps_rd_r) aux_ps_rd_v <= 1'b0;
            if (pl_rd_cmd_v && pl_rd_cmd_r) pl_rd_cmd_v <= 1'b0;

            // Aux 128b -> 64b split tracker
            if (aux_128_need) begin
                if (aux_half_v && aux_64_pop) begin
                    aux_half_v <= 1'b0;
                end else if (!aux_half_v && aux_ps_v && aux_64_pop) begin
                    aux_half_d <= p3_d[127:64];
                    aux_half_v <= 1'b1;
                end
            end else begin
                aux_half_v <= 1'b0;
            end

            // W1C AP_DONE
            if (axi_wr_fire && !wr_a[16] && !wr_a[15] && (wr_a[7:2] == 6'h00) && wr_d[1]) begin
                reg_done <= 1'b0;
            end

            case (fsm)
                S_IDLE: begin
                    if (host_start_pulse && (reg_desc_count != 16'd0)) begin
                        reg_busy  <= 1'b1;
                        reg_done  <= 1'b0;
                        reg_swing_total_ps <= 32'd0;
                        reg_swing_total_pl <= 32'd0;
                        pc        <= 11'd0;
                        fetch_idx <= 4'd0;
                        fsm       <= S_FETCH;
                    end
                end

                // Fetch 8 x 32-bit descriptor words from DESC_BRAM (2-cycle registered read, 0 cascade!)
                S_FETCH: begin
                    if (fetch_idx < 4'd8) begin
                        desc_rd_q <= desc_bram[{pc, fetch_idx[2:0]}];
                    end
                    desc_rd_q2 <= desc_rd_q;
                    if (fetch_idx >= 4'd2) begin
                        dw[fetch_idx - 4'd2] <= desc_rd_q2;
                    end
                    if (fetch_idx == 4'd9) begin
                        // dw0 bit 15: WAIT for the attention lane; a lane descriptor waits for the queue register
                        if ((!cur_flags[11] || attn_idle) && !(to_lane && m_axis_attn_desc_tvalid)) fsm <= S_DECODE;
                    end else begin
                        fetch_idx <= fetch_idx + 4'd1;
                    end
                end

                S_DECODE: begin
                    demux_ps_reset <= 1'b1;
                    demux_pl_reset <= 1'b1;
                    gemv_ps_active <= 1'b0;
                    gemv_pl_active <= 1'b0;
                    bench_active   <= 1'b0;
                    hp3_aux_mode   <= 1'b0;
                    aux_128_need   <= 1'b0;
                    copy_io_pipe   <= 1'b0;
                    if (to_lane) begin
                        m_axis_attn_desc_tdata  <= {dw[7], dw[6], (cur_op == OP_GQA_ROPE) ? {16'd0, reg_pos} : dw[5],
                                                    dw[4], dw[3], dw[2], dw[1], dw[0]};
                        m_axis_attn_desc_tvalid <= 1'b1;
                    end

                    case (cur_op)
                        OP_COPY_IO: begin
                            op_cnt0 <= 16'd0;
                            op_exp0 <= dw[2][15:0];
                            wr_off0 <= dw[1][14:0];
                            io_ptr  <= dw[1][26:15];
                            if (cur_flags[1]) begin
                                // Bulk PS DDR4 -> URAM DMA via HP3 (40-bit addr)
                                hp3_aux_mode <= 1'b1;
                                aux_128_need <= 1'b1;
                                aux_ps_rd_a  <= {dw[4][7:0], dw[3]};
                                aux_ps_rd_b  <= {13'd0, dw[2][15:0], 3'b000}; // beats * 8 bytes (mult of 16B)
                                aux_ps_rd_v  <= 1'b1;
                            end else if (cur_flags[0]) begin
                                // URAM -> IO_BRAM
                                ra_bank  <= cur_flags[3:2];
                                ra_off   <= dw[1][14:0];
                                ra_cnt   <= dw[2][15:0];
                                ra_start <= 1'b1;
                            end else begin
                                // IO_BRAM -> URAM
                                io_fab_ra <= dw[1][26:15];
                            end
                            fsm <= S_COPY_IO;
                        end

                        OP_GEMV_LOAD_ACT: begin
                            if (cur_flags[0]) begin
                                m_axis_gemv_ps_cmd_tdata  <= {32'd0, dw[2]};
                                m_axis_gemv_ps_cmd_tvalid <= 1'b1;
                            end
                            if (cur_flags[1]) begin
                                m_axis_gemv_pl_cmd_tdata  <= {32'd0, dw[2]};
                                m_axis_gemv_pl_cmd_tvalid <= 1'b1;
                            end
                            ra_bank  <= cur_flags[3:2];
                            ra_off   <= dw[1][14:0];
                            ra_cnt   <= dw[3][15:0];
                            ra_start <= 1'b1;
                            if (cur_flags[1] && cur_flags[6]) begin
                                rb_bank  <= cur_flags[5:4];
                                rb_off   <= dw[1][30:16];
                                rb_cnt   <= dw[3][15:0];
                                rb_start <= 1'b1;
                            end
                            fsm <= S_LOAD_ACT;
                        end

                        OP_GEMV_RUN: begin
                            demux_num_chunks <= gemv_num_chunks;
                            demux_eff_batch  <= gemv_eff_batch;
                            ps_out_done <= !cur_flags[0];
                            pl_out_done <= !cur_flags[1];
                            wr_off0     <= dw[7][14:0];
                            wr_off1     <= dw[7][30:16];
                            op_cnt0     <= 16'd0;
                            op_cnt1     <= 16'd0;

                            if (cur_flags[0]) begin
                                m_axis_gemv_ps_cmd_tdata  <= {16'd0, dw[2][15:0], dw[1]};
                                m_axis_gemv_ps_cmd_tvalid <= 1'b1;
                                ps_col_addr     <= {ps_hi_ext, dw[3]};
                                ps_col_bytes    <= dw[4];
                                ps_col_disjoint <= 1'b0;
                                ps_col_start    <= 1'b1;
                                gemv_ps_active  <= 1'b1;
                            end
                            if (cur_flags[1]) begin
                                m_axis_gemv_pl_cmd_tdata  <= {16'd0, dw[2][31:16], dw[1]};
                                m_axis_gemv_pl_cmd_tvalid <= 1'b1;
                                pl_fifo_flush <= 1'b1;
                                pl_rd_cmd_a   <= {dw[0][16], dw[5]}; // 33-bit PL addr!
                                pl_rd_cmd_b   <= dw[6];
                                pl_rd_cmd_v   <= 1'b1;
                                gemv_pl_active <= 1'b1;
                            end
                            fsm <= S_GEMV_RUN;
                        end

                        OP_VEC_NORM: begin
                            ps_out_done <= 1'b0;
                            m_axis_norm_cmd_tdata  <= {dw[4], dw[3]};
                            m_axis_norm_cmd_tvalid <= 1'b1;
                            if (cur_flags[8]) begin
                                m_axis_gemv_ps_cmd_tdata  <= {32'd0, dw[6]};
                                m_axis_gemv_ps_cmd_tvalid <= 1'b1;
                            end
                            if (cur_flags[9]) begin
                                m_axis_gemv_pl_cmd_tdata  <= {32'd0, dw[6]};
                                m_axis_gemv_pl_cmd_tvalid <= 1'b1;
                            end
                            ra_bank  <= cur_flags[1:0];
                            ra_off   <= dw[1][14:0];
                            ra_cnt   <= {2'd0, dw[3][16:3]};
                            ra_start <= 1'b1;
                            wr_off0  <= dw[2][14:0];
                            if (cur_flags[6]) begin
                                // Gamma from PS DDR4 via HP3
                                hp3_aux_mode <= 1'b1;
                                aux_128_need <= 1'b1;
                                aux_ps_rd_a  <= {ps_hi_ext, dw[5]};
                                aux_ps_rd_b  <= {15'd0, dw[3][16:3], 3'b000};
                                aux_ps_rd_v  <= 1'b1;
                            end else if ((dw[3][2:0] == 3'd0) ? !dw[3][24] : (dw[3][2:0] != 3'd5)) begin
                                // Secondary input B from URAM (RMSNorm without gamma and SCAN take none)
                                rb_bank  <= cur_flags[3:2];
                                rb_off   <= dw[1][30:16];
                                rb_cnt   <= {2'd0, dw[3][16:3]};
                                rb_start <= 1'b1;
                            end
                            fsm <= S_VEC_NORM;
                        end

                        OP_GQA_ROPE: fsm <= S_NEXT; // runs in the attention lane

                        OP_BW_BENCH: begin
                            bench_active <= 1'b1;
                            if (cur_flags[0]) begin
                                ps_col_addr     <= {ps_hi_ext, dw[1]};
                                ps_col_bytes    <= dw[2];
                                ps_col_disjoint <= cur_flags[2];
                                ps_col_start    <= 1'b1;
                            end
                            if (cur_flags[1]) begin
                                pl_fifo_flush <= 1'b1;
                                pl_rd_cmd_a   <= {dw[0][16], dw[3]};
                                pl_rd_cmd_b   <= dw[4];
                                pl_rd_cmd_v   <= 1'b1;
                            end
                            fsm <= S_BW_BENCH;
                        end

                        OP_GEMV_SWING: begin
                            demux_num_chunks <= gemv_num_chunks;
                            demux_eff_batch  <= gemv_eff_batch;
                            pl_fifo_flush    <= 1'b1;
                            gemv_ps_active   <= cur_flags[0];
                            gemv_pl_active   <= cur_flags[1];
                            sw_head          <= 10'd0;
                            sw_tail          <= dw[2][9:0];
                            sw_ps_cap        <= dw[2][19:10];
                            sw_pl_cap        <= dw[2][29:20];
                            sw_ps_claimed    <= 10'd0;
                            sw_pl_claimed    <= 10'd0;
                            sw_ps_busy       <= 1'b0;
                            sw_pl_busy       <= 1'b0;
                            sw_ps_out_done   <= 1'b0;
                            sw_pl_out_done   <= 1'b0;
                            sw_ps_addr       <= {ps_hi_ext, dw[3]};
                            sw_pl_addr       <= {dw[0][16], dw[5]};
                            sw_ps_uram_next  <= dw[6][14:0];
                            sw_pl_uram_next  <= dw[7][14:0]; // dst_base + (num_tiles-1)*tile_out_beats
                            sw_ps_row_base   <= 32'd0;
                            sw_pl_row_base   <= {dw[7][31:16], 2'b00}; // (num_tiles-1)*tile_rq*4 for ARGMAX!
                            fsm <= S_GEMV_SWING;
                        end

                        default: fsm <= S_NEXT;
                    endcase
                end

                // ------------------------------------------------------------
                // OP_COPY_IO execution
                // ------------------------------------------------------------
                S_COPY_IO: begin
                    if (cur_flags[1]) begin
                        // Bulk PS DDR4 -> URAM
                        if (aux_64_v) begin
                            fab_u_we0 <= 1'b1;
                            fab_u_bk0 <= cur_flags[3:2];
                            fab_u_wa0 <= wr_off0;
                            fab_u_wd0 <= aux_64_d;
                            wr_off0   <= wr_off0 + 15'd1;
                            op_cnt0   <= op_cnt0 + 16'd1;
                        end
                        if ((op_cnt0 == op_exp0) && !b3_busy && !aux_ps_rd_v) begin
                            aux_128_need <= 1'b0;
                            hp3_aux_mode <= 1'b0;
                            fsm <= S_NEXT;
                        end
                    end else if (cur_flags[0]) begin
                        // URAM -> IO_BRAM
                        if (ra_tvalid) begin
                            io_fab_we <= 1'b1;
                            io_fab_wa <= io_ptr;
                            io_fab_wd <= ra_tdata;
                            io_ptr    <= io_ptr + 12'd1;
                            op_cnt0   <= op_cnt0 + 16'd1;
                        end
                        if ((op_cnt0 == op_exp0) && !ra_active) fsm <= S_NEXT;
                    end else begin
                        // IO_BRAM -> URAM (1-cycle read pipeline via io_fab_re)
                        if (op_cnt0 < op_exp0) begin
                            io_ptr       <= io_ptr + 12'd1;
                            copy_io_wa   <= wr_off0;
                            wr_off0      <= wr_off0 + 15'd1;
                            op_cnt0      <= op_cnt0 + 16'd1;
                            copy_io_pipe <= 1'b1;
                        end else begin
                            copy_io_pipe <= 1'b0;
                        end
                        if (copy_io_pipe) begin
                            fab_u_we0 <= 1'b1;
                            fab_u_bk0 <= cur_flags[3:2];
                            fab_u_wa0 <= copy_io_wa;
                            fab_u_wd0 <= io_rd_q;
                        end
                        if ((op_cnt0 == op_exp0) && !copy_io_pipe) fsm <= S_NEXT;
                    end
                end

                // ------------------------------------------------------------
                // OP_GEMV_LOAD_ACT execution
                // ------------------------------------------------------------
                S_LOAD_ACT: begin
                    if (!m_axis_gemv_ps_cmd_tvalid && !m_axis_gemv_pl_cmd_tvalid && !ra_active && !rb_active) begin
                        fsm <= S_NEXT;
                    end
                end

                // ------------------------------------------------------------
                // OP_GEMV_RUN execution (Dual-Core Parallel PS + PL!)
                // ------------------------------------------------------------
                S_GEMV_RUN: begin
                    if (gemv_is_proj) begin
                        if (s_axis_gemv_ps_out_tvalid && s_axis_gemv_ps_out_tready) begin
                            fab_u_we0 <= 1'b1;
                            fab_u_bk0 <= cur_flags[3:2];
                            fab_u_wa0 <= wr_off0;
                            fab_u_wd0 <= s_axis_gemv_ps_out_tdata;
                            wr_off0   <= wr_off0 + 15'd1;
                            if (s_axis_gemv_ps_out_tlast) ps_out_done <= 1'b1;
                        end
                        if (s_axis_gemv_pl_out_tvalid && s_axis_gemv_pl_out_tready) begin
                            fab_u_we1 <= 1'b1;
                            fab_u_bk1 <= cur_flags[5:4];
                            fab_u_wa1 <= wr_off1;
                            fab_u_wd1 <= s_axis_gemv_pl_out_tdata;
                            wr_off1   <= wr_off1 + 15'd1;
                            if (s_axis_gemv_pl_out_tlast) pl_out_done <= 1'b1;
                        end
                    end else begin // ARGMAX / TOPK64: results stream to the merge (m_axis_attn_res)
                        if (s_axis_gemv_ps_out_tvalid && s_axis_gemv_ps_out_tready && s_axis_gemv_ps_out_tlast) ps_out_done <= 1'b1;
                        if (s_axis_gemv_pl_out_tvalid && s_axis_gemv_pl_out_tready && s_axis_gemv_pl_out_tlast) pl_out_done <= 1'b1;
                    end

                    if (ps_out_done && pl_out_done && !ps_col_start && !pl_rd_cmd_v && !ps_col_busy && !pl_rd_busy) begin
                        gemv_ps_active <= 1'b0;
                        gemv_pl_active <= 1'b0;
                        fsm <= S_NEXT;
                    end
                end

                // ------------------------------------------------------------
                // OP_VEC_NORM execution
                // ------------------------------------------------------------
                S_VEC_NORM: begin
                    if (s_axis_norm_out_tvalid && s_axis_norm_out_tready) begin
                        fab_u_we0 <= 1'b1;
                        fab_u_bk0 <= cur_flags[5:4];
                        fab_u_wa0 <= wr_off0;
                        fab_u_wd0 <= s_axis_norm_out_tdata;
                        wr_off0   <= wr_off0 + 15'd1;
                        if (s_axis_norm_out_tlast) begin
                            ps_out_done <= 1'b1;
                        end
                    end
                    if (ps_out_done && !b3_busy && !aux_ps_rd_v && !ra_active && !rb_active &&
                        !m_axis_gemv_ps_cmd_tvalid && !m_axis_gemv_pl_cmd_tvalid) begin
                        aux_128_need <= 1'b0;
                        hp3_aux_mode <= 1'b0;
                        fsm <= S_NEXT;
                    end
                end

                // ------------------------------------------------------------
                // OP_BW_BENCH execution (Isolated PS / PL / Dual-DDR4 Sweep!)
                // ------------------------------------------------------------
                S_BW_BENCH: begin
                    if (!ps_col_start && !pl_rd_cmd_v && !ps_col_busy && !pl_rd_busy && (pl_fifo_cnt == 9'd0)) begin
                        bench_active <= 1'b0;
                        fsm <= S_NEXT;
                    end
                end

                // ------------------------------------------------------------
                // OP_GEMV_SWING execution (Double-Ended Atomic head++/tail-- Work-Stealing!)
                // ------------------------------------------------------------
                S_GEMV_SWING: begin : swing_exec_blk
                    reg ps_can_claim, pl_can_claim, ps_claim_now, pl_claim_now;
                    reg ps_done_tile, pl_done_tile;

                    // 1. Drain outputs from Core 0 (PS) and Core 1 (PL) via clean priority arbiter
                    if (gemv_is_proj) begin
                        if (s_axis_gemv_ps_out_tvalid && s_axis_gemv_ps_out_tready) begin
                            fab_u_we0 <= 1'b1;
                            fab_u_bk0 <= cur_flags[3:2];
                            fab_u_wa0 <= wr_off0;
                            fab_u_wd0 <= s_axis_gemv_ps_out_tdata;
                            wr_off0   <= wr_off0 + 15'd1;
                            if (s_axis_gemv_ps_out_tlast) sw_ps_out_done <= 1'b1;
                        end else if (s_axis_gemv_pl_out_tvalid && s_axis_gemv_pl_out_tready) begin
                            fab_u_we0 <= 1'b1;
                            fab_u_bk0 <= cur_flags[3:2];
                            fab_u_wa0 <= wr_off1;
                            fab_u_wd0 <= s_axis_gemv_pl_out_tdata;
                            wr_off1   <= wr_off1 + 15'd1;
                            if (s_axis_gemv_pl_out_tlast) sw_pl_out_done <= 1'b1;
                        end
                    end else if (gemv_is_argmax) begin // results stream to the merge (m_axis_attn_res)
                        if (s_axis_gemv_ps_out_tvalid && s_axis_gemv_ps_out_tready && s_axis_gemv_ps_out_tlast) sw_ps_out_done <= 1'b1;
                        if (s_axis_gemv_pl_out_tvalid && s_axis_gemv_pl_out_tready && s_axis_gemv_pl_out_tlast) sw_pl_out_done <= 1'b1;
                    end

                    // 2. Retire completed tile per core
                    ps_done_tile = sw_ps_busy && sw_ps_out_done &&
                                   !m_axis_gemv_ps_cmd_tvalid && !ps_col_start && !ps_col_busy;
                    pl_done_tile = sw_pl_busy && sw_pl_out_done &&
                                   !m_axis_gemv_pl_cmd_tvalid && !pl_rd_cmd_v && !pl_rd_busy && (pl_fifo_cnt == 9'd0);
                    if (ps_done_tile) begin
                        sw_ps_busy     <= 1'b0;
                        sw_ps_out_done <= 1'b0;
                    end
                    if (pl_done_tile) begin
                        sw_pl_busy     <= 1'b0;
                        sw_pl_out_done <= 1'b0;
                    end

                    // 3. Atomic 1-cycle double-ended rendezvous claim (head++ for PS, tail-- for PL)
                    ps_can_claim = cur_flags[0] && (sw_ps_claimed < sw_ps_cap) && (sw_head < sw_tail);
                    ps_claim_now = !sw_ps_busy && ps_can_claim;
                    pl_can_claim = cur_flags[1] && (sw_pl_claimed < sw_pl_cap) &&
                                   ((sw_head + {9'd0, ps_claim_now}) < sw_tail);
                    pl_claim_now = !sw_pl_busy && pl_can_claim;

                    if (ps_claim_now) begin
                        sw_head                   <= sw_head + 10'd1;
                        sw_ps_claimed             <= sw_ps_claimed + 10'd1;
                        reg_swing_total_ps        <= reg_swing_total_ps + 32'd1;
                        sw_ps_busy                <= 1'b1;
                        sw_ps_out_done            <= 1'b0;
                        wr_off0                   <= sw_ps_uram_next;
                        sw_ps_uram_next           <= sw_ps_uram_next + sw_tile_beats;
                        sw_ps_row_cur             <= sw_ps_row_base;
                        sw_ps_row_base            <= sw_ps_row_base + sw_tile_rows;
                        demux_ps_reset            <= 1'b1;
                        m_axis_gemv_ps_cmd_tdata  <= {21'd0, sw_tile_rq, dw[1]};
                        m_axis_gemv_ps_cmd_tvalid <= 1'b1;
                        ps_col_addr               <= sw_ps_addr;
                        ps_col_bytes              <= dw[4];
                        ps_col_disjoint           <= 1'b0;
                        ps_col_start              <= 1'b1;
                        sw_ps_addr                <= sw_ps_addr + {8'd0, dw[4]};
                    end

                    if (pl_claim_now) begin
                        sw_tail                   <= sw_tail - 10'd1;
                        sw_pl_claimed             <= sw_pl_claimed + 10'd1;
                        reg_swing_total_pl        <= reg_swing_total_pl + 32'd1;
                        sw_pl_busy                <= 1'b1;
                        sw_pl_out_done            <= 1'b0;
                        wr_off1                   <= sw_pl_uram_next;
                        sw_pl_uram_next           <= sw_pl_uram_next - sw_tile_beats;
                        sw_pl_row_cur             <= sw_pl_row_base;
                        sw_pl_row_base            <= sw_pl_row_base - sw_tile_rows;
                        demux_pl_reset            <= 1'b1;
                        m_axis_gemv_pl_cmd_tdata  <= {21'd0, sw_tile_rq, dw[1]};
                        m_axis_gemv_pl_cmd_tvalid <= 1'b1;
                        pl_rd_cmd_a               <= sw_pl_addr;
                        pl_rd_cmd_b               <= dw[4];
                        pl_rd_cmd_v               <= 1'b1;
                        sw_pl_addr                <= sw_pl_addr + {1'b0, dw[4]};
                    end

                    // 4. Completion gate: both cores retired & no more claimable tiles
                    if (!sw_ps_busy && !sw_pl_busy && !ps_claim_now && !pl_claim_now) begin
                        gemv_ps_active  <= 1'b0;
                        gemv_pl_active  <= 1'b0;
                        reg_swing_stats <= {6'd0, sw_pl_claimed, 6'd0, sw_ps_claimed};
                        fsm <= S_NEXT;
                    end
                end

                S_NEXT: begin
                    if ({5'd0, pc} + 16'd1 >= reg_desc_count) begin
                        if (attn_idle && !s_axis_attn_app_cmd_tvalid && !pl_wr_busy) begin
                            reg_busy <= 1'b0;
                            reg_done <= 1'b1;
                            fsm      <= S_IDLE;
                        end
                    end else begin
                        pc        <= pc + 11'd1;
                        fetch_idx <= 4'd0;
                        fsm       <= S_FETCH;
                    end
                end

                default: fsm <= S_IDLE;
            endcase
        end
    end
endmodule
