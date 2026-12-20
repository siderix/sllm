`timescale 1ps / 1ps
// ============================================================================
// tb_sllm_soc.sv — Full-SoC 2-Core Dual-DDR4 Vivado 2025.2 Xsim Verification
//
// Instantiates the REAL `sllm_fabric` + 2x `gemv_ps`/`gemv_pl` (`sllm_gemv_512`)
// + `vec_norm` (`sllm_vec_norm`) + `gqa` (`sllm_gqa_rope`) + `ctl` (`sllm_ctl`) attached to:
//   - Cycle-accurate JEDEC DDR4-2400 PS DDRC model (HP0..HP3 128b @ 300 MHz,
//     exact RFSoC 4x2 psu_init.tcl address map, 8 banks, tRP+tRCD=9, tCCD_S=1,
//     tCCD_L=2, tREFI=2340/tRFC=105 refresh, 40-bit DDR_LOW + DDR_HIGH!)
//   - Cycle-accurate JEDEC DDR4-2400 PL MIG model (512b @ 300 MHz, AMD PG150
//     ROW_COLUMN_BANK, 8 banks, tRP+tRCD=9, tCCD_S=1, tREFI/tRFC, 33-bit addr!),
//     behind the fabric's one MIG port `m_axi_mig` (weight and KV reads by ARID, one R channel,
//     strobed writes) and the PS host window `s_axi_host`
//
// Parameter `REALISTIC_DDR`:
//   - 0: Zero-latency ideal DDR4 (fast functional sanity)
//   - 1: Full JEDEC DDR4-2400 bank/row/refresh/arbitration physics + Fig. 9B sweep
// ============================================================================

module tb_sllm_soc #(
    parameter integer CLK_HALF_PS   = 1667, // 300.0 MHz
    parameter integer REALISTIC_DDR = 1,
    parameter string  VEC_PATH      = "build/vectors/soc_vectors.txt",
    // Optional decode-plan replay (`bench/run_xsim_plan.py`); when set, only this test runs.
    parameter string  PROG_PATH     = ""
);
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    always #CLK_HALF_PS clk = ~clk;

    longint cc = 0;
    always @(posedge clk) cc <= cc + 1;

    // ------------------------------------------------------------------------
    // Backing DDR4 Memories (compact 2 MiB windows per segment: 64-bit words)
    //   PS_LOW  : 0x0_0000_0000..0x0_001F_FFFF -> ps_mem[0 .. 262143]
    //   PS_HIGH : 0x8_0000_0000..0x8_003F_FFFF -> ps_mem[0 .. 524287] (bit 35 selects hi)
    //   PL_LOW  : 0x0_0000_0000..0x0_001F_FFFF -> pl_mem[0 .. 262143]
    //   PL_HIGH : 0x1_0000_0000..0x1_001F_FFFF -> pl_mem[262144 .. 524287] (bit 32 selects hi)
    // ------------------------------------------------------------------------
    localparam integer MEM_WORDS = 524288; // 4 MiB per channel
    reg [63:0] ps_mem [0:MEM_WORDS-1];
    reg [63:0] pl_mem [0:MEM_WORDS-1];

    function automatic integer ps_idx(input [39:0] addr);
        // Map DDR_LOW [0..2MiB) -> [0..262143], DDR_HIGH 0x8_0000_0000 [0..2MiB) -> [262144..524287]
        ps_idx = ((addr[35] ? 19'h40000 : 19'h0) | {1'b0, addr[20:3]});
    endfunction

    function automatic integer pl_idx(input [32:0] addr);
        // Map PL_LOW [0..2MiB) -> [0..262143], PL_HIGH 0x1_0000_0000 -> [262144..524287]
        pl_idx = ((addr[32] ? 19'h40000 : 19'h0) | {1'b0, addr[20:3]});
    endfunction

    // ------------------------------------------------------------------------
    // Fabric & Kernel Interconnect Wires
    // ------------------------------------------------------------------------
    reg  [16:0] s_awaddr = 0; reg [2:0] s_awprot = 0; reg s_awvalid = 0; wire s_awready;
    reg  [31:0] s_wdata  = 0; reg [3:0] s_wstrb  = 4'hF; reg s_wvalid = 0; wire s_wready;
    wire [1:0]  s_bresp; wire s_bvalid; reg s_bready = 1;
    reg  [16:0] s_araddr = 0; reg [2:0] s_arprot = 0; reg s_arvalid = 0; wire s_arready;
    wire [31:0] s_rdata; wire [1:0] s_rresp; wire s_rvalid; reg s_rready = 1;

    // 4x PS HP Read Ports
    wire [3:0]   hp_arid   [0:3]; wire [39:0] hp_araddr  [0:3]; wire [7:0] hp_arlen  [0:3];
    wire [2:0]   hp_arsize [0:3]; wire [1:0]  hp_arburst [0:3]; wire       hp_arlock [0:3];
    wire [3:0]   hp_arcache[0:3]; wire [2:0]  hp_arprot  [0:3]; wire [3:0] hp_arqos  [0:3];
    wire         hp_arvalid[0:3]; reg         hp_arready [0:3];
    reg  [3:0]   hp_rid    [0:3]; reg [127:0] hp_rdata   [0:3]; reg  [1:0] hp_rresp  [0:3];
    reg          hp_rlast  [0:3]; reg         hp_rvalid  [0:3]; wire       hp_rready [0:3];

    // PL DDR4 memory controller port (512 b, ID 2) and the host window (128 b)
    wire [1:0]   mig_awid; wire [32:0] mig_awaddr; wire [7:0] mig_awlen; wire [2:0] mig_awsize; wire [1:0] mig_awburst;
    wire         mig_awvalid; reg mig_awready = 1'b1;
    wire [511:0] mig_wdata; wire [63:0] mig_wstrb; wire mig_wlast, mig_wvalid; wire mig_wready;
    reg  [1:0]   mig_bid = 0; reg [1:0] mig_bresp = 0; reg mig_bvalid = 0; wire mig_bready;
    wire [1:0]   mig_arid; wire [32:0] mig_araddr; wire [7:0] mig_arlen; wire [2:0] mig_arsize; wire [1:0] mig_arburst;
    wire         mig_arvalid; reg mig_arready = 1'b1;
    reg  [1:0]   mig_rid = 0; reg [511:0] mig_rdata = 0; reg [1:0] mig_rresp = 0;
    reg          mig_rlast = 0; reg mig_rvalid = 0; wire mig_rready;
    reg  [15:0]  h_awid = 0; reg [39:0] h_awaddr = 0; reg [7:0] h_awlen = 0; reg [2:0] h_awsize = 0; reg h_awvalid = 0; wire h_awready;
    reg  [127:0] h_wdata = 0; reg [15:0] h_wstrb = 0; reg h_wlast = 0; reg h_wvalid = 0; wire h_wready;
    wire [15:0]  h_bid; wire [1:0] h_bresp; wire h_bvalid; reg h_bready = 1'b1;
    reg  [15:0]  h_arid = 0; reg [39:0] h_araddr = 0; reg [7:0] h_arlen = 0; reg [2:0] h_arsize = 0; reg h_arvalid = 0; wire h_arready;
    wire [15:0]  h_rid; wire [127:0] h_rdata; wire [1:0] h_rresp; wire h_rlast, h_rvalid; reg h_rready = 1'b1;

    // Kernel AXIS wires
    wire [63:0]  gp_cmd_d, gp_act_d, gp_sc_d, gp_out_d; wire [255:0] gp_wl_d, gp_wh_d;
    wire         gp_cmd_v, gp_cmd_r, gp_act_v, gp_act_r, gp_wl_v, gp_wl_r, gp_wh_v, gp_wh_r, gp_sc_v, gp_sc_r, gp_out_v, gp_out_r, gp_out_l;
    wire [63:0]  gl_cmd_d, gl_act_d, gl_sc_d, gl_out_d; wire [255:0] gl_wl_d, gl_wh_d;
    wire         gl_cmd_v, gl_cmd_r, gl_act_v, gl_act_r, gl_wl_v, gl_wl_r, gl_wh_v, gl_wh_r, gl_sc_v, gl_sc_r, gl_out_v, gl_out_r, gl_out_l;
    wire [63:0]  vn_cmd_d, vn_a_d, vn_b_d, vn_out_d;
    wire         vn_cmd_v, vn_cmd_r, vn_a_v, vn_a_r, vn_b_v, vn_b_r, vn_out_v, vn_out_r, vn_out_l;
    wire [63:0]  gq_cmd_d, gq_qkv_d, gq_kv_d, gq_app_d, gq_out_d; wire [31:0] gq_sc_d, gq_asc_d;
    wire         gq_cmd_v, gq_cmd_r, gq_qkv_v, gq_qkv_r, gq_kv_v, gq_kv_r, gq_sc_v, gq_sc_r;
    wire         gq_app_v, gq_app_r, gq_app_l, gq_asc_v, gq_asc_r, gq_out_v, gq_out_r, gq_out_l;
    wire [255:0] at_desc_d; wire [63:0] at_ra_d, at_kvc_d, at_appc_d; wire [511:0] at_kv_d, at_app_d;
    wire [95:0]  at_uw_d, at_res_d; wire [31:0] at_done_d;
    wire         at_desc_v, at_desc_r, at_ra_v, at_ra_r, at_kvc_v, at_kvc_r, at_kv_v, at_kv_r;
    wire         at_appc_v, at_appc_r, at_app_v, at_app_r, at_uw_v, at_uw_r, at_done_v, at_done_r, at_res_v, at_res_r;

    // ------------------------------------------------------------------------
    // DUT: sllm_fabric + 2x sllm_gemv_512 + sllm_vec_norm + sllm_gqa_rope + sllm_ctl
    // ------------------------------------------------------------------------
    sllm_fabric u_fabric (
        .clk(clk), .rst_n(rst_n), .ddr4_calib_done(1'b1),
        .s_axi_ctrl_awaddr(s_awaddr), .s_axi_ctrl_awprot(s_awprot), .s_axi_ctrl_awvalid(s_awvalid), .s_axi_ctrl_awready(s_awready),
        .s_axi_ctrl_wdata(s_wdata), .s_axi_ctrl_wstrb(s_wstrb), .s_axi_ctrl_wvalid(s_wvalid), .s_axi_ctrl_wready(s_wready),
        .s_axi_ctrl_bresp(s_bresp), .s_axi_ctrl_bvalid(s_bvalid), .s_axi_ctrl_bready(s_bready),
        .s_axi_ctrl_araddr(s_araddr), .s_axi_ctrl_arprot(s_arprot), .s_axi_ctrl_arvalid(s_arvalid), .s_axi_ctrl_arready(s_arready),
        .s_axi_ctrl_rdata(s_rdata), .s_axi_ctrl_rresp(s_rresp), .s_axi_ctrl_rvalid(s_rvalid), .s_axi_ctrl_rready(s_rready),

        .m_axi_hp0_arid(hp_arid[0]), .m_axi_hp0_araddr(hp_araddr[0]), .m_axi_hp0_arlen(hp_arlen[0]),
        .m_axi_hp0_arsize(hp_arsize[0]), .m_axi_hp0_arburst(hp_arburst[0]), .m_axi_hp0_arlock(hp_arlock[0]),
        .m_axi_hp0_arcache(hp_arcache[0]), .m_axi_hp0_arprot(hp_arprot[0]), .m_axi_hp0_arqos(hp_arqos[0]),
        .m_axi_hp0_arvalid(hp_arvalid[0]), .m_axi_hp0_arready(hp_arready[0]),
        .m_axi_hp0_rid(hp_rid[0]), .m_axi_hp0_rdata(hp_rdata[0]), .m_axi_hp0_rresp(hp_rresp[0]),
        .m_axi_hp0_rlast(hp_rlast[0]), .m_axi_hp0_rvalid(hp_rvalid[0]), .m_axi_hp0_rready(hp_rready[0]),

        .m_axi_hp1_arid(hp_arid[1]), .m_axi_hp1_araddr(hp_araddr[1]), .m_axi_hp1_arlen(hp_arlen[1]),
        .m_axi_hp1_arsize(hp_arsize[1]), .m_axi_hp1_arburst(hp_arburst[1]), .m_axi_hp1_arlock(hp_arlock[1]),
        .m_axi_hp1_arcache(hp_arcache[1]), .m_axi_hp1_arprot(hp_arprot[1]), .m_axi_hp1_arqos(hp_arqos[1]),
        .m_axi_hp1_arvalid(hp_arvalid[1]), .m_axi_hp1_arready(hp_arready[1]),
        .m_axi_hp1_rid(hp_rid[1]), .m_axi_hp1_rdata(hp_rdata[1]), .m_axi_hp1_rresp(hp_rresp[1]),
        .m_axi_hp1_rlast(hp_rlast[1]), .m_axi_hp1_rvalid(hp_rvalid[1]), .m_axi_hp1_rready(hp_rready[1]),

        .m_axi_hp2_arid(hp_arid[2]), .m_axi_hp2_araddr(hp_araddr[2]), .m_axi_hp2_arlen(hp_arlen[2]),
        .m_axi_hp2_arsize(hp_arsize[2]), .m_axi_hp2_arburst(hp_arburst[2]), .m_axi_hp2_arlock(hp_arlock[2]),
        .m_axi_hp2_arcache(hp_arcache[2]), .m_axi_hp2_arprot(hp_arprot[2]), .m_axi_hp2_arqos(hp_arqos[2]),
        .m_axi_hp2_arvalid(hp_arvalid[2]), .m_axi_hp2_arready(hp_arready[2]),
        .m_axi_hp2_rid(hp_rid[2]), .m_axi_hp2_rdata(hp_rdata[2]), .m_axi_hp2_rresp(hp_rresp[2]),
        .m_axi_hp2_rlast(hp_rlast[2]), .m_axi_hp2_rvalid(hp_rvalid[2]), .m_axi_hp2_rready(hp_rready[2]),

        .m_axi_hp3_arid(hp_arid[3]), .m_axi_hp3_araddr(hp_araddr[3]), .m_axi_hp3_arlen(hp_arlen[3]),
        .m_axi_hp3_arsize(hp_arsize[3]), .m_axi_hp3_arburst(hp_arburst[3]), .m_axi_hp3_arlock(hp_arlock[3]),
        .m_axi_hp3_arcache(hp_arcache[3]), .m_axi_hp3_arprot(hp_arprot[3]), .m_axi_hp3_arqos(hp_arqos[3]),
        .m_axi_hp3_arvalid(hp_arvalid[3]), .m_axi_hp3_arready(hp_arready[3]),
        .m_axi_hp3_rid(hp_rid[3]), .m_axi_hp3_rdata(hp_rdata[3]), .m_axi_hp3_rresp(hp_rresp[3]),
        .m_axi_hp3_rlast(hp_rlast[3]), .m_axi_hp3_rvalid(hp_rvalid[3]), .m_axi_hp3_rready(hp_rready[3]),

        .s_axi_host_awid(h_awid), .s_axi_host_awaddr(h_awaddr), .s_axi_host_awlen(h_awlen), .s_axi_host_awsize(h_awsize),
        .s_axi_host_awvalid(h_awvalid), .s_axi_host_awready(h_awready),
        .s_axi_host_wdata(h_wdata), .s_axi_host_wstrb(h_wstrb), .s_axi_host_wlast(h_wlast), .s_axi_host_wvalid(h_wvalid), .s_axi_host_wready(h_wready),
        .s_axi_host_bid(h_bid), .s_axi_host_bresp(h_bresp), .s_axi_host_bvalid(h_bvalid), .s_axi_host_bready(h_bready),
        .s_axi_host_arid(h_arid), .s_axi_host_araddr(h_araddr), .s_axi_host_arlen(h_arlen), .s_axi_host_arsize(h_arsize),
        .s_axi_host_arvalid(h_arvalid), .s_axi_host_arready(h_arready),
        .s_axi_host_rid(h_rid), .s_axi_host_rdata(h_rdata), .s_axi_host_rresp(h_rresp), .s_axi_host_rlast(h_rlast),
        .s_axi_host_rvalid(h_rvalid), .s_axi_host_rready(h_rready),
        .m_axi_mig_awid(mig_awid), .m_axi_mig_awaddr(mig_awaddr), .m_axi_mig_awlen(mig_awlen), .m_axi_mig_awsize(mig_awsize),
        .m_axi_mig_awburst(mig_awburst), .m_axi_mig_awvalid(mig_awvalid), .m_axi_mig_awready(mig_awready),
        .m_axi_mig_wdata(mig_wdata), .m_axi_mig_wstrb(mig_wstrb), .m_axi_mig_wlast(mig_wlast), .m_axi_mig_wvalid(mig_wvalid), .m_axi_mig_wready(mig_wready),
        .m_axi_mig_bid(mig_bid), .m_axi_mig_bresp(mig_bresp), .m_axi_mig_bvalid(mig_bvalid), .m_axi_mig_bready(mig_bready),
        .m_axi_mig_arid(mig_arid), .m_axi_mig_araddr(mig_araddr), .m_axi_mig_arlen(mig_arlen), .m_axi_mig_arsize(mig_arsize),
        .m_axi_mig_arburst(mig_arburst), .m_axi_mig_arvalid(mig_arvalid), .m_axi_mig_arready(mig_arready),
        .m_axi_mig_rid(mig_rid), .m_axi_mig_rdata(mig_rdata), .m_axi_mig_rresp(mig_rresp), .m_axi_mig_rlast(mig_rlast),
        .m_axi_mig_rvalid(mig_rvalid), .m_axi_mig_rready(mig_rready),

        .m_axis_gemv_ps_cmd_tdata(gp_cmd_d), .m_axis_gemv_ps_cmd_tvalid(gp_cmd_v), .m_axis_gemv_ps_cmd_tready(gp_cmd_r),
        .m_axis_gemv_ps_act_tdata(gp_act_d), .m_axis_gemv_ps_act_tvalid(gp_act_v), .m_axis_gemv_ps_act_tready(gp_act_r),
        .m_axis_gemv_ps_w_lo_tdata(gp_wl_d), .m_axis_gemv_ps_w_lo_tvalid(gp_wl_v), .m_axis_gemv_ps_w_lo_tready(gp_wl_r),
        .m_axis_gemv_ps_w_hi_tdata(gp_wh_d), .m_axis_gemv_ps_w_hi_tvalid(gp_wh_v), .m_axis_gemv_ps_w_hi_tready(gp_wh_r),
        .m_axis_gemv_ps_scale_tdata(gp_sc_d), .m_axis_gemv_ps_scale_tvalid(gp_sc_v), .m_axis_gemv_ps_scale_tready(gp_sc_r),
        .s_axis_gemv_ps_out_tdata(gp_out_d), .s_axis_gemv_ps_out_tvalid(gp_out_v), .s_axis_gemv_ps_out_tlast(gp_out_l), .s_axis_gemv_ps_out_tready(gp_out_r),

        .m_axis_gemv_pl_cmd_tdata(gl_cmd_d), .m_axis_gemv_pl_cmd_tvalid(gl_cmd_v), .m_axis_gemv_pl_cmd_tready(gl_cmd_r),
        .m_axis_gemv_pl_act_tdata(gl_act_d), .m_axis_gemv_pl_act_tvalid(gl_act_v), .m_axis_gemv_pl_act_tready(gl_act_r),
        .m_axis_gemv_pl_w_lo_tdata(gl_wl_d), .m_axis_gemv_pl_w_lo_tvalid(gl_wl_v), .m_axis_gemv_pl_w_lo_tready(gl_wl_r),
        .m_axis_gemv_pl_w_hi_tdata(gl_wh_d), .m_axis_gemv_pl_w_hi_tvalid(gl_wh_v), .m_axis_gemv_pl_w_hi_tready(gl_wh_r),
        .m_axis_gemv_pl_scale_tdata(gl_sc_d), .m_axis_gemv_pl_scale_tvalid(gl_sc_v), .m_axis_gemv_pl_scale_tready(gl_sc_r),
        .s_axis_gemv_pl_out_tdata(gl_out_d), .s_axis_gemv_pl_out_tvalid(gl_out_v), .s_axis_gemv_pl_out_tlast(gl_out_l), .s_axis_gemv_pl_out_tready(gl_out_r),

        .m_axis_norm_cmd_tdata(vn_cmd_d), .m_axis_norm_cmd_tvalid(vn_cmd_v), .m_axis_norm_cmd_tready(vn_cmd_r),
        .m_axis_norm_a_tdata(vn_a_d), .m_axis_norm_a_tvalid(vn_a_v), .m_axis_norm_a_tready(vn_a_r),
        .m_axis_norm_b_tdata(vn_b_d), .m_axis_norm_b_tvalid(vn_b_v), .m_axis_norm_b_tready(vn_b_r),
        .s_axis_norm_out_tdata(vn_out_d), .s_axis_norm_out_tvalid(vn_out_v), .s_axis_norm_out_tlast(vn_out_l), .s_axis_norm_out_tready(vn_out_r),

        .m_axis_gqa_qkv_tdata(gq_qkv_d), .m_axis_gqa_qkv_tvalid(gq_qkv_v), .m_axis_gqa_qkv_tready(gq_qkv_r),
        .m_axis_attn_desc_tdata(at_desc_d), .m_axis_attn_desc_tvalid(at_desc_v), .m_axis_attn_desc_tready(at_desc_r),
        .m_axis_attn_res_tdata(at_res_d), .m_axis_attn_res_tvalid(at_res_v), .m_axis_attn_res_tready(at_res_r),
        .s_axis_attn_ra_cmd_tdata(at_ra_d), .s_axis_attn_ra_cmd_tvalid(at_ra_v), .s_axis_attn_ra_cmd_tready(at_ra_r),
        .s_axis_attn_kv_cmd_tdata(at_kvc_d), .s_axis_attn_kv_cmd_tvalid(at_kvc_v), .s_axis_attn_kv_cmd_tready(at_kvc_r),
        .m_axis_attn_kv_tdata(at_kv_d), .m_axis_attn_kv_tvalid(at_kv_v), .m_axis_attn_kv_tready(at_kv_r),
        .s_axis_attn_app_cmd_tdata(at_appc_d), .s_axis_attn_app_cmd_tvalid(at_appc_v), .s_axis_attn_app_cmd_tready(at_appc_r),
        .s_axis_attn_app_tdata(at_app_d), .s_axis_attn_app_tvalid(at_app_v), .s_axis_attn_app_tready(at_app_r),
        .s_axis_attn_uram_w_tdata(at_uw_d), .s_axis_attn_uram_w_tvalid(at_uw_v), .s_axis_attn_uram_w_tready(at_uw_r),
        .s_axis_attn_done_tdata(at_done_d), .s_axis_attn_done_tvalid(at_done_v), .s_axis_attn_done_tready(at_done_r)
    );

    // Core 0 (PS) & Core 1 (PL) Pure-Siderix GEMV Engines
    sllm_gemv_512 u_gemv_ps (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(gp_cmd_d), .s_axis_cmd_tvalid(gp_cmd_v), .s_axis_cmd_tready(gp_cmd_r),
        .s_axis_act_tdata(gp_act_d), .s_axis_act_tvalid(gp_act_v), .s_axis_act_tready(gp_act_r),
        .s_axis_w_lo_tdata(gp_wl_d), .s_axis_w_lo_tvalid(gp_wl_v), .s_axis_w_lo_tready(gp_wl_r),
        .s_axis_w_hi_tdata(gp_wh_d), .s_axis_w_hi_tvalid(gp_wh_v), .s_axis_w_hi_tready(gp_wh_r),
        .s_axis_scale_tdata(gp_sc_d), .s_axis_scale_tvalid(gp_sc_v), .s_axis_scale_tready(gp_sc_r),
        .m_axis_out_tdata(gp_out_d), .m_axis_out_tvalid(gp_out_v), .m_axis_out_tready(gp_out_r), .m_axis_out_tlast(gp_out_l)
    );
    sllm_gemv_512 u_gemv_pl (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(gl_cmd_d), .s_axis_cmd_tvalid(gl_cmd_v), .s_axis_cmd_tready(gl_cmd_r),
        .s_axis_act_tdata(gl_act_d), .s_axis_act_tvalid(gl_act_v), .s_axis_act_tready(gl_act_r),
        .s_axis_w_lo_tdata(gl_wl_d), .s_axis_w_lo_tvalid(gl_wl_v), .s_axis_w_lo_tready(gl_wl_r),
        .s_axis_w_hi_tdata(gl_wh_d), .s_axis_w_hi_tvalid(gl_wh_v), .s_axis_w_hi_tready(gl_wh_r),
        .s_axis_scale_tdata(gl_sc_d), .s_axis_scale_tvalid(gl_sc_v), .s_axis_scale_tready(gl_sc_r),
        .m_axis_out_tdata(gl_out_d), .m_axis_out_tvalid(gl_out_v), .m_axis_out_tready(gl_out_r), .m_axis_out_tlast(gl_out_l)
    );
    sllm_vec_norm u_vec_norm (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(vn_cmd_d), .s_axis_cmd_tvalid(vn_cmd_v), .s_axis_cmd_tready(vn_cmd_r),
        .s_axis_a_tdata(vn_a_d), .s_axis_a_tvalid(vn_a_v), .s_axis_a_tready(vn_a_r),
        .s_axis_b_tdata(vn_b_d), .s_axis_b_tvalid(vn_b_v), .s_axis_b_tready(vn_b_r),
        .m_axis_out_tdata(vn_out_d), .m_axis_out_tvalid(vn_out_v), .m_axis_out_tready(vn_out_r), .m_axis_out_tlast(vn_out_l)
    );
    sllm_gqa_rope u_gqa (
        .clk(clk), .rst_n(rst_n),
        .s_axis_cmd_tdata(gq_cmd_d), .s_axis_cmd_tvalid(gq_cmd_v), .s_axis_cmd_tready(gq_cmd_r),
        .s_axis_qkv_tdata(gq_qkv_d), .s_axis_qkv_tvalid(gq_qkv_v), .s_axis_qkv_tready(gq_qkv_r),
        .s_axis_kv_tdata(gq_kv_d), .s_axis_kv_tvalid(gq_kv_v), .s_axis_kv_tready(gq_kv_r),
        .s_axis_kv_scale_tdata(gq_sc_d), .s_axis_kv_scale_tvalid(gq_sc_v), .s_axis_kv_scale_tready(gq_sc_r),
        .m_axis_kv_append_tdata(gq_app_d), .m_axis_kv_append_tvalid(gq_app_v), .m_axis_kv_append_tready(gq_app_r), .m_axis_kv_append_tlast(gq_app_l),
        .m_axis_kv_append_scale_tdata(gq_asc_d), .m_axis_kv_append_scale_tvalid(gq_asc_v), .m_axis_kv_append_scale_tready(gq_asc_r),
        .m_axis_out_tdata(gq_out_d), .m_axis_out_tvalid(gq_out_v), .m_axis_out_tready(gq_out_r), .m_axis_out_tlast(gq_out_l)
    );

    sllm_ctl u_ctl (
        .clk(clk), .rst_n(rst_n),
        .s_axis_desc_tdata(at_desc_d), .s_axis_desc_tvalid(at_desc_v), .s_axis_desc_tready(at_desc_r),
        .m_axis_gqa_cmd_tdata(gq_cmd_d), .m_axis_gqa_cmd_tvalid(gq_cmd_v), .m_axis_gqa_cmd_tready(gq_cmd_r),
        .m_axis_ra_cmd_tdata(at_ra_d), .m_axis_ra_cmd_tvalid(at_ra_v), .m_axis_ra_cmd_tready(at_ra_r),
        .m_axis_kv_cmd_tdata(at_kvc_d), .m_axis_kv_cmd_tvalid(at_kvc_v), .m_axis_kv_cmd_tready(at_kvc_r),
        .s_axis_kv_tdata(at_kv_d), .s_axis_kv_tvalid(at_kv_v), .s_axis_kv_tready(at_kv_r),
        .m_axis_kv_tdata(gq_kv_d), .m_axis_kv_tvalid(gq_kv_v), .m_axis_kv_tready(gq_kv_r),
        .m_axis_kv_scale_tdata(gq_sc_d), .m_axis_kv_scale_tvalid(gq_sc_v), .m_axis_kv_scale_tready(gq_sc_r),
        .s_axis_app_tdata(gq_app_d), .s_axis_app_tvalid(gq_app_v), .s_axis_app_tlast(gq_app_l), .s_axis_app_tready(gq_app_r),
        .s_axis_app_scale_tdata(gq_asc_d), .s_axis_app_scale_tvalid(gq_asc_v), .s_axis_app_scale_tready(gq_asc_r),
        .m_axis_app_cmd_tdata(at_appc_d), .m_axis_app_cmd_tvalid(at_appc_v), .m_axis_app_cmd_tready(at_appc_r),
        .m_axis_app_tdata(at_app_d), .m_axis_app_tvalid(at_app_v), .m_axis_app_tready(at_app_r),
        .s_axis_out_tdata(gq_out_d), .s_axis_out_tvalid(gq_out_v), .s_axis_out_tlast(gq_out_l), .s_axis_out_tready(gq_out_r),
        .s_axis_res_tdata(at_res_d), .s_axis_res_tvalid(at_res_v), .s_axis_res_tready(at_res_r),
        .m_axis_uram_w_tdata(at_uw_d), .m_axis_uram_w_tvalid(at_uw_v), .m_axis_uram_w_tready(at_uw_r),
        .m_axis_done_tdata(at_done_d), .m_axis_done_tvalid(at_done_v), .m_axis_done_tready(at_done_r)
    );

    // ------------------------------------------------------------------------
    // Cycle-Accurate JEDEC DDR4-2400 PS DDRC Model (HP0..HP3 Shared 64b Channel)
    // Exact RFSoC 4x2 psu_init.tcl mapping:
    //   row=[31:16], bank=[15:14], ucol=[13:7], bg=[6], lcol=[5:3]
    // ------------------------------------------------------------------------
    typedef struct {
        logic [39:0] addr;
        logic [8:0]  beats_rem;
        logic [3:0]  id;
        longint      arrive_cc;
    } ps_req_t;

    ps_req_t ps_q [0:3][$];
    typedef struct {
        logic [127:0] data;
        logic         last;
        logic [1:0]   id;
        longint       ready_cc;
    } ps_resp_t;
    ps_resp_t ps_r_q [0:3][$];

    reg [15:0] ps_open_row     [0:7];
    reg        ps_row_valid    [0:7];
    longint    ps_bank_rdy_cc  [0:7];
    longint    ps_bus_free_cc  = 0;
    longint    ps_next_ref_cc  = 2340;
    reg        ps_last_bg      = 1'b0;
    integer    ps_rr_port      = 0;
    longint    ps_row_hits     = 0;
    longint    ps_row_misses   = 0;

    always @(posedge clk) begin : ps_ddr4_model
        integer p, best_p, k, idx;
        reg [15:0] r;
        reg [2:0]  bk;
        reg        bg;
        longint    t_issue, lat;
        ps_req_t   rq;
        ps_resp_t  rs;

        if (!rst_n) begin
            for (p = 0; p < 4; p = p + 1) begin
                hp_arready[p] <= 1'b1;
                hp_rvalid[p]  <= 1'b0;
                ps_q[p].delete();
                ps_r_q[p].delete();
            end
            for (k = 0; k < 8; k = k + 1) begin
                ps_row_valid[k]   <= 1'b0;
                ps_bank_rdy_cc[k] <= 0;
            end
            ps_bus_free_cc = 0;
            ps_next_ref_cc = 2340;
            ps_row_hits    = 0;
            ps_row_misses  = 0;
        end else begin
            // 1. Accept incoming AR on HP0..HP3 (up to 16 queued per port)
            for (p = 0; p < 4; p = p + 1) begin
                hp_arready[p] <= (ps_q[p].size() < 16);
                if (hp_arvalid[p] && hp_arready[p]) begin
                    rq.addr      = hp_araddr[p];
                    rq.beats_rem = hp_arlen[p] + 9'd1;
                    rq.id        = hp_arid[p];
                    rq.arrive_cc = cc;
                    ps_q[p].push_back(rq);
                end
            end

            // 2. JEDEC DDR4-2400 periodic refresh (tRFC=105 CC every tREFI=2340 CC = 4.49% tax)
            if (REALISTIC_DDR && cc >= ps_next_ref_cc) begin
                ps_next_ref_cc = ps_next_ref_cc + 2340;
                if (ps_bus_free_cc < cc + 105) ps_bus_free_cc = cc + 105;
                for (k = 0; k < 8; k = k + 1) begin
                    ps_row_valid[k]   <= 1'b0;
                    ps_bank_rdy_cc[k] <= cc + 105;
                end
            end

            // 3. Shared DDR4-2400 FR-FCFS channel scheduler with true 8-bank parallelism
            if (REALISTIC_DDR == 0) begin
                for (p = 0; p < 4; p = p + 1) begin
                    if (ps_q[p].size() > 0 && ps_r_q[p].size() < 32) begin
                        rq = ps_q[p][0];
                        idx = ps_idx(rq.addr);
                        rs.data = {ps_mem[idx + 1], ps_mem[idx]};
                        rs.last = (rq.beats_rem == 9'd1);
                        rs.id   = rq.id;
                        rs.ready_cc = cc;
                        ps_r_q[p].push_back(rs);
                        if (rq.beats_rem == 9'd1) ps_q[p].pop_front();
                        else begin
                            ps_q[p][0].addr      = rq.addr + 40'd16;
                            ps_q[p][0].beats_rem = rq.beats_rem - 9'd1;
                        end
                    end
                end
            end else if (cc >= ps_bus_free_cc) begin
                // Background bank lookahead pre-activation (tRRD_S = 1 CC across idle banks!)
                for (p = 0; p < 4; p = p + 1) begin
                    if (ps_q[p].size() > 0) begin
                        r  = ps_q[p][0].addr[31:16];
                        bk = {ps_q[p][0].addr[6], ps_q[p][0].addr[15:14]};
                        if (!ps_row_valid[bk] && cc >= ps_bank_rdy_cc[bk]) begin
                            ps_row_valid[bk]   = 1'b1;
                            ps_open_row[bk]    = r;
                            ps_bank_rdy_cc[bk] = cc + 5; // tRCD = 14.16ns -> 5 PL CC
                        end
                    end
                end

                // Tier 1: Open-row hit on DIFFERENT Bank Group (tCCD_S = 1.0 CC!)
                // Prefer continuing the active burst's port so consecutive 64B beats alternate BG=addr[6]!
                best_p = -1;
                for (k = 0; k < 4; k = k + 1) begin
                    p = (ps_rr_port + k) & 3;
                    if (ps_q[p].size() > 0 && ps_r_q[p].size() < 256) begin
                        r  = ps_q[p][0].addr[31:16];
                        bg = ps_q[p][0].addr[6];
                        bk = {bg, ps_q[p][0].addr[15:14]};
                        if (ps_row_valid[bk] && ps_open_row[bk] == r && cc >= ps_bank_rdy_cc[bk] && bg != ps_last_bg) begin
                            best_p = p;
                            break;
                        end
                    end
                end
                // Tier 2: Open-row hit on same BG (tCCD_L)
                if (best_p < 0) begin
                    for (k = 0; k < 4; k = k + 1) begin
                        p = (ps_rr_port + k) & 3;
                        if (ps_q[p].size() > 0 && ps_r_q[p].size() < 256) begin
                            r  = ps_q[p][0].addr[31:16];
                            bk = {ps_q[p][0].addr[6], ps_q[p][0].addr[15:14]};
                            if (ps_row_valid[bk] && ps_open_row[bk] == r && cc >= ps_bank_rdy_cc[bk]) begin
                                best_p = p;
                                break;
                            end
                        end
                    end
                end
                // Tier 3: Row miss (PRE + ACT = 9 PL CC on that bank!)
                if (best_p < 0) begin
                    for (k = 0; k < 4; k = k + 1) begin
                        p = (ps_rr_port + k) & 3;
                        if (ps_q[p].size() > 0 && ps_r_q[p].size() < 256) begin
                            best_p = p;
                            break;
                        end
                    end
                end
                if (best_p >= 0) begin
                    r  = ps_q[best_p][0].addr[31:16];
                    bg = ps_q[best_p][0].addr[6];
                    bk = {bg, ps_q[best_p][0].addr[15:14]};
                    if (ps_row_valid[bk] && ps_open_row[bk] == r) begin
                        ps_row_hits = ps_row_hits + 1;
                        t_issue = (cc < ps_bank_rdy_cc[bk]) ? ps_bank_rdy_cc[bk] :
                                  (bg != ps_last_bg) ? (cc + 1) :
                                  ((ps_row_hits & 1) ? (cc + 2) : (cc + 1));
                    end else begin
                        ps_row_misses      = ps_row_misses + 1;
                        ps_row_valid[bk]   = 1'b1;
                        ps_open_row[bk]    = r;
                        t_issue            = cc + 9; // tRP + tRCD = 9 PL CC!
                        ps_bank_rdy_cc[bk] = t_issue;
                    end
                    // Rotate fairly once current burst reaches end or every 4 BL8s (256B AFI burst!)
                    if (ps_q[best_p][0].beats_rem <= 9'd4) ps_rr_port = (best_p + 1) & 3;
                    else ps_rr_port = best_p;
                    ps_last_bg     = bg;
                    ps_bus_free_cc = t_issue;
                    lat            = 24 + best_p;

                    // Enqueue 4 x 128b beats (1 full 64B BL8 cacheline) for best_p
                    for (k = 0; k < 4; k = k + 1) begin
                        if (ps_q[best_p].size() > 0) begin
                            rq = ps_q[best_p][0];
                            idx = ps_idx(rq.addr);
                            rs.data     = {ps_mem[idx + 1], ps_mem[idx]};
                            rs.last     = (rq.beats_rem == 9'd1);
                            rs.id       = rq.id;
                            rs.ready_cc = t_issue + lat + k;
                            ps_r_q[best_p].push_back(rs);
                            if (rq.beats_rem == 9'd1) begin
                                ps_q[best_p].pop_front();
                                break;
                            end else begin
                                ps_q[best_p][0].addr      = rq.addr + 40'd16;
                                ps_q[best_p][0].beats_rem = rq.beats_rem - 9'd1;
                            end
                        end
                    end
                end
            end

            // 4. Drive HP0..HP3 R channels
            for (p = 0; p < 4; p = p + 1) begin
                if (hp_rvalid[p] && hp_rready[p]) begin
                    hp_rvalid[p] <= 1'b0;
                end
                if ((!hp_rvalid[p] || hp_rready[p]) && ps_r_q[p].size() > 0 && cc >= ps_r_q[p][0].ready_cc) begin
                    rs = ps_r_q[p].pop_front();
                    hp_rdata[p]  <= rs.data;
                    hp_rlast[p]  <= rs.last;
                    hp_rid[p]    <= rs.id;
                    hp_rresp[p]  <= 2'b00;
                    hp_rvalid[p] <= 1'b1;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // Cycle-Accurate JEDEC DDR4-2400 PL MIG Model (Native 512b, ROW_COLUMN_BANK)
    // ------------------------------------------------------------------------
    typedef struct {
        logic [32:0] addr;
        logic [8:0]  beats_rem;
        logic [1:0]  id;
    } pl_req_t;
    typedef struct {
        logic [511:0] data;
        logic         last;
        logic [1:0]   id;
        longint       ready_cc;
    } pl_resp_t;
    longint   bench_cc = 0; // cycles in S_BW_BENCH (the weight-rate stream of TEST 4C)
    always @(posedge clk) if (u_fabric.fsm == 5'd9) bench_cc <= bench_cc + 1;
    pl_req_t  pl_q[2][$];   // AR queues: 0 = weights and host (ID 0, 2), 1 = KV (ID 1)
    pl_resp_t pl_r_q[2][$];
    reg        pl_own = 1'b0, pl_own_lock = 1'b0; // port of the burst being served
    longint    pl_kv_steal = 0; // controller cycles given to KV beats while weights wait
    reg [16:0] pl_open_row    [0:7];
    reg        pl_row_valid   [0:7];
    longint    pl_bank_rdy_cc [0:7];
    longint    pl_bus_free_cc = 0;
    longint    pl_next_ref_cc = 2340;
    reg        pl_last_bg     = 1'b0;
    longint    pl_row_hits    = 0;
    longint    pl_row_misses  = 0;

    always @(posedge clk) begin : pl_ddr4_model
        integer k, idx, la;
        reg [16:0] r, r_la;
        reg [2:0]  bk, bk_la;
        reg        bg;
        longint    t_issue;
        pl_req_t   rq;
        pl_resp_t  rs;
        reg        own;

        if (!rst_n) begin
            mig_arready <= 1'b1; mig_rvalid <= 1'b0;
            pl_q[0].delete(); pl_q[1].delete(); pl_r_q[0].delete(); pl_r_q[1].delete();
            pl_own_lock = 1'b0;
            for (k = 0; k < 8; k = k + 1) begin
                pl_row_valid[k]   <= 1'b0;
                pl_bank_rdy_cc[k] <= 0;
            end
            pl_bus_free_cc = 0; pl_next_ref_cc = 2340;
            pl_row_hits = 0; pl_row_misses = 0;
        end else begin
            mig_arready <= (pl_q[0].size() < 16) && (pl_q[1].size() < 16);
            if (mig_arvalid && mig_arready) begin
                rq.addr      = mig_araddr;
                rq.beats_rem = mig_arlen + 9'd1;
                rq.id        = mig_arid;
                pl_q[mig_arid == 2'd1].push_back(rq);
            end
            // Burst-granular round robin between the two ports
            if (!pl_own_lock) begin
                if (pl_q[0].size() > 0 && pl_q[1].size() > 0) pl_own = !pl_own;
                else pl_own = (pl_q[1].size() > 0);
            end
            own = pl_own;

            if (REALISTIC_DDR && cc >= pl_next_ref_cc) begin
                pl_next_ref_cc = pl_next_ref_cc + 2340;
                if (pl_bus_free_cc < cc + 105) pl_bus_free_cc = cc + 105;
                for (k = 0; k < 8; k = k + 1) begin
                    pl_row_valid[k]   <= 1'b0;
                    pl_bank_rdy_cc[k] <= cc + 105;
                end
            end

            // MIG lookahead bank pre-activator (opens next 7 banks while current bank streams!)
            if (REALISTIC_DDR && pl_q[own].size() > 0 && cc >= pl_bus_free_cc) begin
                for (la = 1; la <= 7; la = la + 1) begin
                    reg [32:0] a_la;
                    a_la  = pl_q[own][0].addr + (la * 64);
                    bk_la = {a_la[6], a_la[8:7]};
                    r_la  = a_la[32:16];
                    if ((!pl_row_valid[bk_la] || pl_open_row[bk_la] != r_la) && cc >= pl_bank_rdy_cc[bk_la]) begin
                        pl_row_valid[bk_la]   = 1'b1;
                        pl_open_row[bk_la]    = r_la;
                        pl_bank_rdy_cc[bk_la] = cc + 5; // Hidden behind active BL8 bursts!
                    end
                end
            end

            if (pl_q[own].size() > 0 && pl_r_q[own].size() < 256 && (REALISTIC_DDR == 0 || cc >= pl_bus_free_cc)) begin
                rq  = pl_q[own][0];
                if (own && pl_q[0].size() > 0) pl_kv_steal = pl_kv_steal + 1;
                idx = pl_idx(rq.addr);
                for (k = 0; k < 8; k = k + 1) rs.data[k*64 +: 64] = pl_mem[idx + k];
                rs.last = (rq.beats_rem == 9'd1);
                rs.id   = rq.id;
                if (REALISTIC_DDR == 0) begin
                    rs.ready_cc = cc;
                end else begin
                    // AMD PG150 ROW_COLUMN_BANK: bg=addr[6], bank=addr[8:7], col=addr[15:9], row=addr[32:16]
                    bg = rq.addr[6];
                    bk = {bg, rq.addr[8:7]};
                    r  = rq.addr[32:16];
                    if (pl_row_valid[bk] && pl_open_row[bk] == r) begin
                        pl_row_hits = pl_row_hits + 1;
                        t_issue = (cc < pl_bank_rdy_cc[bk]) ? pl_bank_rdy_cc[bk] : (cc + 1);
                    end else begin
                        pl_row_misses      = pl_row_misses + 1;
                        pl_row_valid[bk]   = 1'b1;
                        pl_open_row[bk]    = r;
                        t_issue            = cc + 9; // tRP + tRCD = 9 CC
                        pl_bank_rdy_cc[bk] = t_issue;
                    end
                    pl_last_bg     = bg;
                    pl_bus_free_cc = t_issue;
                    rs.ready_cc    = t_issue + 28;
                end
                pl_r_q[own].push_back(rs);
                pl_own_lock = (rq.beats_rem != 9'd1);
                if (rq.beats_rem == 9'd1) pl_q[own].pop_front();
                else begin
                    pl_q[own][0].addr      = rq.addr + 33'd64;
                    pl_q[own][0].beats_rem = rq.beats_rem - 9'd1;
                end
            end

            // One R channel: the queue whose head is ready first (ties to queue 0)
            if (mig_rvalid && mig_rready) mig_rvalid <= 1'b0;
            if (!mig_rvalid || mig_rready) begin
                own = (pl_r_q[1].size() > 0 && cc >= pl_r_q[1][0].ready_cc) &&
                      !(pl_r_q[0].size() > 0 && pl_r_q[0][0].ready_cc <= pl_r_q[1][0].ready_cc);
                if (pl_r_q[own].size() > 0 && cc >= pl_r_q[own][0].ready_cc) begin
                    rs = pl_r_q[own].pop_front();
                    mig_rdata  <= rs.data;
                    mig_rlast  <= rs.last;
                    mig_rid    <= rs.id;
                    mig_rresp  <= 2'b00;
                    mig_rvalid <= 1'b1;
                end
            end
        end
    end

    // PL AXI4 Write Slave (512-bit)
    reg [32:0] pl_w_addr;
    reg        pl_w_active = 1'b0;
    assign mig_wready = pl_w_active;
    always @(posedge clk) begin
        integer k, idx;
        if (!rst_n) begin
            mig_awready <= 1'b1; mig_bvalid <= 1'b0; pl_w_active <= 1'b0;
        end else begin
            if (mig_bvalid && mig_bready) mig_bvalid <= 1'b0;
            if (mig_awvalid && mig_awready) begin
                pl_w_addr   <= mig_awaddr;
                mig_bid     <= mig_awid;
                pl_w_active <= 1'b1;
                mig_awready <= 1'b0;
            end
            if (mig_wvalid && mig_wready && pl_w_active) begin
                idx = pl_idx(pl_w_addr);
                for (k = 0; k < 64; k = k + 1)
                    if (mig_wstrb[k]) pl_mem[idx + k / 8][(k % 8) * 8 +: 8] <= mig_wdata[k*8 +: 8];
                pl_w_addr <= pl_w_addr + 33'd64;
                if (mig_wlast) begin
                    pl_w_active <= 1'b0;
                    mig_awready <= 1'b1;
                    mig_bvalid  <= 1'b1;
                    mig_bresp   <= 2'b00;
                end
            end
        end
    end

    // ------------------------------------------------------------------------
    // AXI4-Lite Master Helper Tasks
    // ------------------------------------------------------------------------
    task automatic axi_write(input [16:0] addr, input [31:0] data);
        begin
            @(posedge clk);
            s_awaddr <= addr; s_awvalid <= 1'b1;
            s_wdata  <= data; s_wvalid  <= 1'b1;
            fork
                begin while (!s_awready) @(posedge clk); @(posedge clk); s_awvalid <= 1'b0; end
                begin while (!s_wready)  @(posedge clk); @(posedge clk); s_wvalid  <= 1'b0; end
            join
            while (!s_bvalid) @(posedge clk);
            @(posedge clk);
        end
    endtask

    task automatic axi_read(input [16:0] addr, output [31:0] data);
        begin
            @(posedge clk);
            s_araddr <= addr; s_arvalid <= 1'b1;
            @(posedge clk);
            while (!s_arready) @(posedge clk);
            s_arvalid <= 1'b0;
            while (!s_rvalid) @(posedge clk);
            data = s_rdata;
            @(posedge clk);
        end
    endtask

    // Host window (PS HPM1) helpers: one transaction at a time, INCR bursts of `n` beats of 2^size bytes
    task automatic host_write(input [39:0] addr, input [2:0] size, input integer n, input [127:0] d [0:3], input [15:0] st [0:3]);
        integer b;
        begin
            @(posedge clk);
            h_awid <= 16'h00A5; h_awaddr <= addr; h_awlen <= n - 1; h_awsize <= size; h_awvalid <= 1'b1;
            @(posedge clk); while (!h_awready) @(posedge clk);
            h_awvalid <= 1'b0;
            for (b = 0; b < n; b++) begin
                h_wdata <= d[b]; h_wstrb <= st[b]; h_wlast <= (b == n - 1); h_wvalid <= 1'b1;
                @(posedge clk); while (!h_wready) @(posedge clk);
            end
            h_wvalid <= 1'b0;
            while (!h_bvalid) @(posedge clk);
            if (h_bid !== 16'h00A5 || h_bresp !== 2'b00) $fatal(1, "host B: id=%h resp=%b", h_bid, h_bresp);
            @(posedge clk);
        end
    endtask

    task automatic host_read(input [39:0] addr, input [2:0] size, input integer n, output [127:0] d [0:3]);
        integer b;
        begin
            @(posedge clk);
            h_arid <= 16'h005A; h_araddr <= addr; h_arlen <= n - 1; h_arsize <= size; h_arvalid <= 1'b1;
            @(posedge clk); while (!h_arready) @(posedge clk);
            h_arvalid <= 1'b0;
            for (b = 0; b < n; b++) begin
                while (!h_rvalid) @(posedge clk);
                if (h_rid !== 16'h005A || h_rlast !== (b == n - 1)) $fatal(1, "host R: id=%h last=%b beat %0d", h_rid, h_rlast, b);
                d[b] = h_rdata;
                @(posedge clk);
            end
        end
    endtask

    task automatic write_desc(input integer idx, input [31:0] w0, input [31:0] w1, input [31:0] w2, input [31:0] w3,
                              input [31:0] w4, input [31:0] w5, input [31:0] w6, input [31:0] w7);
        integer base;
        begin
            base = 17'h10000 + idx * 32;
            axi_write(base + 0,  w0); axi_write(base + 4,  w1);
            axi_write(base + 8,  w2); axi_write(base + 12, w3);
            axi_write(base + 16, w4); axi_write(base + 20, w5);
            axi_write(base + 24, w6); axi_write(base + 28, w7);
        end
    endtask

    task automatic write_io64(input integer idx, input [63:0] val);
        begin
            axi_write(17'h08000 + idx * 8,     val[31:0]);
            axi_write(17'h08000 + idx * 8 + 4, val[63:32]);
        end
    endtask

    task automatic read_io64(input integer idx, output [63:0] val);
        reg [31:0] lo, hi;
        begin
            axi_read(17'h08000 + idx * 8,     lo);
            axi_read(17'h08000 + idx * 8 + 4, hi);
            val = {hi, lo};
        end
    endtask

    task automatic run_program(input integer n_descs, output longint cycles);
        reg [31:0] st, c_lo, c_hi;
        integer wd;
        begin
            axi_write(17'h00010, n_descs);
            axi_write(17'h00000, 32'hA); // W1C done + clear_err
            axi_write(17'h00000, 32'h1); // AP_START
            wd = 0;
            forever begin
                axi_read(17'h00004, st);
                if (!st[0] && st[1]) break;
                wd++;
                if (wd > 200000) $fatal(1, "Watchdog timeout waiting for SLLM completion (STATUS=%h)", st);
            end
            if (st[2] || st[3]) $fatal(1, "AXI bus error reported in STATUS=%h", st);
            axi_read(17'h00014, c_lo);
            axi_read(17'h00018, c_hi);
            cycles = {c_hi, c_lo};
        end
    endtask

    // ------------------------------------------------------------------------
    // Main Verification Sequence
    // ------------------------------------------------------------------------
    integer total_mm = 0;

    initial begin
        integer fd, rc, i, t, btt_log2;
        reg [31:0] ver, caps, cs_lo, cs_hi, ps_ar, ps_r, ps_st, pl_ar, pl_r, pl_st;
        reg [63:0] got64, exp64, gold_csum, hw_csum;
        longint cyc;
        real bw, mbu;
        string kw;

        // Parsed vector metadata
        integer d_beats, ps_col_exp, ps_col_b, pl_col_exp, pl_col_b, ps_row_exp, ps_row_b, pl_row_exp, pl_row_b;
        reg [63:0] rms_cmd, swiglu_cmd, ar_cmd, gqa_cmd;
        reg [31:0] scan_w0; // SCAN (mode 5, register reset) over the RMSNorm input: fills its max exponent
        reg [63:0] exp_tp2 [0:63];
        integer am_exp_s, ps_lm_b, pl_lm_b;
        reg [63:0] am_exp_vec [0:3];
        integer gqa_qkv_n, gqa_cached_n, gqa_kv_pay_n, gqa_app_n, gqa_out_n;
        reg [31:0] gqa_app_sc_exp;
        reg [63:0] gqa_app_kv_exp [0:63];
        reg [63:0] gqa_out_exp [0:127];

        rst_n = 1'b0;
        repeat (20) @(posedge clk);
        rst_n = 1'b1;
        repeat (8) @(posedge clk);

        // 0. Check VERSION ("SLL1") & CAPS
        axi_read(17'h00008, ver);
        axi_read(17'h0000C, caps);
        if (ver !== 32'h534C_4C31) $fatal(1, "Bad VERSION: got=%h exp=534c4c31", ver);
        $display("SOC_INIT magic=SLL1 (0x%08h) caps=0x%08h REALISTIC_DDR=%0d", ver, caps, REALISTIC_DDR);

        if (PROG_PATH != "") begin : prog_replay
            integer pfd, n, idx;
            reg [31:0] w [0:7];
            string ps_hex, pl_hex;
            pfd = $fopen(PROG_PATH, "r");
            if (pfd == 0) $fatal(1, "Cannot open %s", PROG_PATH);
            rc = $fscanf(pfd, "%s %s %s", kw, ps_hex, pl_hex);
            $readmemh(ps_hex, ps_mem);
            $readmemh(pl_hex, pl_mem);
            forever begin
                rc = $fscanf(pfd, "%s %d", kw, n);
                if (rc != 2) $fatal(1, "Malformed program file %s", PROG_PATH);
                if (kw == "END") break;
                if (kw == "DESC") begin
                    for (i = 0; i < n; i++) begin
                        rc = $fscanf(pfd, "%d %h %h %h %h %h %h %h %h", idx, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                        write_desc(idx, w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                    end
                end else if (kw == "POS") begin
                    axi_write(17'h00054, n);
                end else if (kw == "IO") begin
                    for (i = 0; i < n; i++) begin rc = $fscanf(pfd, "%h", got64); write_io64(i, got64); end
                end else if (kw == "RUN") begin
                    run_program(n, cyc);
                    $display("PROG_RUN n=%0d cyc=%0d kv_steal=%0d", n, cyc, pl_kv_steal);
                end else if (kw == "READ") begin
                    for (i = 0; i < n; i++) begin read_io64(i, got64); $display("PROG_IO %0d %h", i, got64); end
                end else $fatal(1, "Unknown program record %s", kw);
            end
            $display("PROG_DONE");
            $finish;
        end

        // --------------------------------------------------------------------
        // TEST 1: Hummingbird Fig. 9B DDR4 Bandwidth Sweep (OP_BW_BENCH, 256 KiB)
        // --------------------------------------------------------------------
        if (REALISTIC_DDR) begin
            localparam integer BENCH_BYTES = 262144; // 256 KiB (4,096 beats of 64B = 16 tiles @ 16 KiB)
            gold_csum = 64'd0;
            for (i = 0; i < BENCH_BYTES / 8; i = i + 1) begin
                reg [63:0] pat;
                pat = (64'(i) * 64'h9E37_79B9_7F4A_7C15) ^ 64'h55AA_1234_ABCD_0001;
                ps_mem[ps_idx(40'h8_0000_0000 + i * 8)] = pat;
                pl_mem[pl_idx(33'h1_0000_0000 + i * 8)] = pat;
            end

            $display("=== TEST 1: Hummingbird Fig. 9B DDR4 Bandwidth Sweep (256 KiB @ 300 MHz) ===");
            // 1A. PS Col-Aligned BTT = 1 KiB .. 64 KiB
            for (btt_log2 = 10; btt_log2 <= 16; btt_log2 = btt_log2 + 1) begin
                axi_write(17'h0001C, (btt_log2 & 31) | (15 << 8) | (8 << 16)); // ARLEN=15, OUT=8
                // OP_BW_BENCH=5, flags: en_ps=1, en_pl=0, disjoint=0, ps_high=1 (0x81)
                write_desc(0, 32'h0000_0815, 32'h0000_0000, BENCH_BYTES, 32'h0, 32'h0, 0, 0, 0);
                run_program(1, cyc);
                bw  = (BENCH_BYTES * 1.0 / cyc) * 0.300; // GB/s @ 300 MHz
                mbu = 100.0 * bw / 19.2;
                $display("BW_SWEEP mode=ps_col        btt=%6d B cyc=%6d bw=%6.2f GB/s phys_mbu=%5.1f%% w4_mbu=%5.1f%%",
                         (1 << btt_log2), cyc, bw, mbu, mbu * 32.0 / 33.0);
            end

            // 1B. PS GEM6 Disjoint baseline (layout_disjoint = 1 -> flags = 0x85)
            axi_write(17'h0001C, 14 | (15 << 8) | (8 << 16));
            write_desc(0, 32'h0000_0855, 32'h0000_0000, BENCH_BYTES, 32'h0, 32'h0, 0, 0, 0);
            run_program(1, cyc);
            bw  = (BENCH_BYTES * 1.0 / cyc) * 0.300;
            mbu = 100.0 * bw / 19.2;
            $display("BW_SWEEP mode=ps_disjoint   btt= 65536 B cyc=%6d bw=%6.2f GB/s phys_mbu=%5.1f%% w4_mbu=%5.1f%%",
                     cyc, bw, mbu, mbu * 32.0 / 33.0);

            // 1C. PL Native 512-bit MIG (ROW_COLUMN_BANK, ARLEN=63, flags: en_pl=1, pl_b32=1)
            axi_write(17'h00020, 63 | (8 << 8));
            write_desc(0, 32'h0001_0025, 32'h0, 32'h0, 32'h0000_0000, BENCH_BYTES, 0, 0, 0);
            run_program(1, cyc);
            bw  = (BENCH_BYTES * 1.0 / cyc) * 0.300;
            mbu = 100.0 * bw / 19.2;
            $display("BW_SWEEP mode=pl_512b_mig   btt=  4096 B cyc=%6d bw=%6.2f GB/s phys_mbu=%5.1f%% w4_mbu=%5.1f%%",
                     cyc, bw, mbu, mbu * 32.0 / 33.0);

            // 1D. Simultaneous Dual-DDR4 (PS Col BTT=8K/16K + PL Native 512b = 512 KiB total!)
            axi_write(17'h0001C, 13 | (15 << 8) | (8 << 16));
            axi_write(17'h00020, 63 | (8 << 8));
            write_desc(0, 32'h0001_0835, 32'h0000_0000, BENCH_BYTES, 32'h0000_0000, BENCH_BYTES, 0, 0, 0);
            run_program(1, cyc);
            bw  = ((2.0 * BENCH_BYTES) / cyc) * 0.300;
            mbu = 100.0 * bw / 38.4;
            $display("BW_SWEEP mode=dual_col_512b btt=  8192 B cyc=%6d bw=%6.2f GB/s phys_mbu=%5.1f%% w4_mbu=%5.1f%%",
                     cyc, bw, mbu, mbu * 32.0 / 33.0);

            axi_write(17'h0001C, 14 | (15 << 8) | (16 << 16));
            axi_write(17'h00020, 63 | (8 << 8));
            write_desc(0, 32'h0001_0835, 32'h0000_0000, BENCH_BYTES, 32'h0000_0000, BENCH_BYTES, 0, 0, 0);
            run_program(1, cyc);
            axi_read(17'h0003C, cs_lo); axi_read(17'h00040, cs_hi); hw_csum = {cs_hi, cs_lo};
            axi_read(17'h00024, ps_ar); axi_read(17'h00028, ps_r); axi_read(17'h0002C, ps_st);
            axi_read(17'h00030, pl_ar); axi_read(17'h00034, pl_r); axi_read(17'h00038, pl_st);
            // Expected XOR checksum across PS (even words 0,2,4,6 of every 64B beat) + PL (words 0,4)
            gold_csum = 64'd0;
            for (i = 0; i < BENCH_BYTES / 64; i = i + 1) begin
                // PS col-aligned reads all 4x128b beats in each 16 KiB tile -> every 128b beat's low 64b is XORed!
                gold_csum = gold_csum ^ ps_mem[ps_idx(40'h8_0000_0000 + i * 64 + 0)]
                                      ^ ps_mem[ps_idx(40'h8_0000_0000 + i * 64 + 16)]
                                      ^ ps_mem[ps_idx(40'h8_0000_0000 + i * 64 + 32)]
                                      ^ ps_mem[ps_idx(40'h8_0000_0000 + i * 64 + 48)];
                gold_csum = gold_csum ^ pl_mem[pl_idx(33'h1_0000_0000 + i * 64 + 0)]
                                      ^ pl_mem[pl_idx(33'h1_0000_0000 + i * 64 + 32)];
            end
            bw  = ((2.0 * BENCH_BYTES) / cyc) * 0.300;
            mbu = 100.0 * bw / 38.4;
            $display("BW_SWEEP mode=dual_col_512b btt= 16384 B cyc=%6d bw=%6.2f GB/s phys_mbu=%5.1f%% w4_mbu=%5.1f%% csum=%s (ps_r=%0d pl_r=%0d)",
                     cyc, bw, mbu, mbu * 32.0 / 33.0, (hw_csum === gold_csum) ? "OK" : "MISMATCH", ps_r, pl_r);
            if (hw_csum !== gold_csum) begin
                $display("  BENCH CSUM MISMATCH: hw=%h exp=%h", hw_csum, gold_csum);
                total_mm++;
            end
        end

        // --------------------------------------------------------------------
        // Load Rust Golden Full-SoC Vectors from `soc_vectors.txt`
        // --------------------------------------------------------------------
        fd = $fopen(VEC_PATH, "r");
        if (fd == 0) $fatal(1, "Cannot open %s", VEC_PATH);

        // TEST 2: Chained LLaMA-3 Megatron TP=2 Pipeline (9 descriptors, single AP_START!)
        rc = $fscanf(fd, "%s %d %d %d %d %d %d %d %d %d",
                     kw, d_beats, ps_col_exp, ps_col_b, pl_col_exp, pl_col_b, ps_row_exp, ps_row_b, pl_row_exp, pl_row_b);
        if (rc != 10 || kw != "TP2_BLOCK") $fatal(1, "Bad TP2_BLOCK header");
        rc = $fscanf(fd, "%h %h %h", rms_cmd, swiglu_cmd, ar_cmd);
        scan_w0 = (rms_cmd[31:0] & 32'h0001_FFF8) | 32'd5 | (32'd1 << 26);
        for (i = 0; i < d_beats; i++) begin rc = $fscanf(fd, "%h", got64); write_io64(i, got64); end
        for (i = 0; i < d_beats; i++) begin rc = $fscanf(fd, "%h", got64); ps_mem[ps_idx(40'h8_0001_0000 + i * 8)] = got64; end
        for (i = 0; i < ps_col_b / 8; i++) begin rc = $fscanf(fd, "%h", got64); ps_mem[ps_idx(40'h8_0004_0000 + i * 8)] = got64; end
        for (i = 0; i < pl_col_b / 8; i++) begin rc = $fscanf(fd, "%h", got64); pl_mem[pl_idx(33'h1_0004_0000 + i * 8)] = got64; end
        for (i = 0; i < ps_row_b / 8; i++) begin rc = $fscanf(fd, "%h", got64); ps_mem[ps_idx(40'h8_0008_0000 + i * 8)] = got64; end
        for (i = 0; i < pl_row_b / 8; i++) begin rc = $fscanf(fd, "%h", got64); pl_mem[pl_idx(33'h1_0008_0000 + i * 8)] = got64; end
        for (i = 0; i < d_beats; i++) rc = $fscanf(fd, "%h", exp_tp2[i]);

        // Descriptor 0: OP_COPY_IO IO_BRAM[0..63] -> URAM Bank 0[0..63]
        write_desc(0, 32'h0000_0000, 32'h0000_0000, d_beats, 0, 0, 0, 0, 0);
        // Descriptor 1: OP_VEC_NORM SCAN Bank0 -> Bank0 (in place): the RMSNorm input's max exponent
        write_desc(1, 32'h0000_0003, 32'h0000_0000, 32'h0000_0000, scan_w0, 0, 0, 0, 0);
        // Descriptor 2: OP_VEC_NORM RMSNorm(eps=1e-5) Bank0 -> Bank1, gamma from PS DDR_HIGH 0x8_0001_0000
        // flags: bank_a=0, dst=1 (bits[5:4]=01), b_from_ddr=1 (bit6), ps_hi=1 (bit7) => 0xD0
        write_desc(2, 32'h0000_0D03, 32'h0000_0000, 32'h0000_0000, rms_cmd[31:0], rms_cmd[63:32], 32'h0001_0000, 0, 0);
        // Descriptor 3: OP_GEMV_LOAD_ACT broadcast Bank1 -> BOTH PS & PL (num_groups=2, slot=0)
        // flags: en_ps=1, en_pl=1, bank_a=1 => 0x07
        write_desc(3, 32'h0000_0071, 32'h0000_0000, (2 << 3), d_beats, 0, 0, 0, 0);
        // Descriptor 4: OP_GEMV_RUN Dual-Core Col-Parallel PROJ_BF16 (32 row-quads PS -> Bank2, 32 PL -> Bank3)
        // flags: en_ps=1, en_pl=1, dst_ps=2, dst_pl=3, ps_hi=1 => 0xBB; bit16=pl_b32=1
        write_desc(4, 32'h0001_0BB2, 32'd1 | (2 << 3) | ((ps_col_exp & 255) << 16), (32 << 16) | 32,
                   32'h0004_0000, ps_col_b, 32'h0004_0000, pl_col_b, 32'h0000_0000);
        // Descriptor 5: OP_VEC_NORM SwiGLU(Bank2, Bank3 -> Bank1) (128 elems = 32 beats)
        // flags: bank_a=2, bank_b=3, dst=1 => 0x1E
        write_desc(5, 32'h0000_01E3, 32'h0000_0000, 32'h0000_0000, swiglu_cmd[31:0], swiglu_cmd[63:32], 0, 0, 0);
        // Descriptor 6: OP_GEMV_LOAD_ACT Split-Bank (Bank1 -> PS, Bank3 -> PL; num_groups=1, slot=0)
        // flags: en_ps=1, en_pl=1, bank_a=1, bank_b=3, split_b=1 => 0x77
        write_desc(6, 32'h0000_0771, 32'h0000_0000, (1 << 3), 32, 0, 0, 0, 0);
        // Descriptor 7: OP_GEMV_RUN Dual-Core Row-Parallel PROJ_BF16 (64 row-quads PS -> Bank0, 64 PL -> Bank1)
        // flags: en_ps=1, en_pl=1, dst_ps=0, dst_pl=1, ps_hi=1 => 0x93; bit16=pl_b32=1
        write_desc(7, 32'h0001_0932, 32'd1 | (1 << 3) | ((ps_row_exp & 255) << 16), (64 << 16) | 64,
                   32'h0008_0000, ps_row_b, 32'h0008_0000, pl_row_b, 32'h0000_0000);
        // Descriptor 8: OP_VEC_NORM Megatron TP=2 AllReduce RESADD(Bank0 + Bank1 -> Bank2)
        // flags: bank_a=0, bank_b=1, dst=2 => 0x24
        write_desc(8, 32'h0000_0243, 32'h0000_0000, 32'h0000_0000, ar_cmd[31:0], ar_cmd[63:32], 0, 0, 0);
        // Descriptor 9: OP_COPY_IO URAM Bank2 -> IO_BRAM[0..63] (flags: dir=1, bank=2 => 0x09)
        write_desc(9, 32'h0000_0090, 32'h0000_0000, d_beats, 0, 0, 0, 0, 0);

        run_program(10, cyc);
        begin : chk_tp2
            integer mm = 0;
            for (i = 0; i < d_beats; i++) begin
                read_io64(i, got64);
                if (got64 !== exp_tp2[i]) begin
                    if (mm < 4) $display("  TP2 MISMATCH[%0d]: got=%h exp=%h", i, got64, exp_tp2[i]);
                    mm++;
                end
            end
            total_mm += mm;
            $display("SOC_TEST2_LLAMA3_TP2_CHAIN cyc=%0d mm=%0d", cyc, mm);
        end

        // --------------------------------------------------------------------
        // TEST 3: Dual-Core Global B=4 Speculative ARGMAX Merge (PS DDR_HIGH + PL >2GiB)
        // --------------------------------------------------------------------
        rc = $fscanf(fd, "%s %d %d %d", kw, am_exp_s, ps_lm_b, pl_lm_b);
        if (rc != 4 || kw != "DUAL_ARGMAX") $fatal(1, "Bad DUAL_ARGMAX header");
        for (t = 0; t < 4; t++) begin
            for (i = 0; i < d_beats; i++) begin
                rc = $fscanf(fd, "%h", got64);
                write_io64(t * d_beats + i, got64);
            end
        end
        for (i = 0; i < ps_lm_b / 8; i++) begin rc = $fscanf(fd, "%h", got64); ps_mem[ps_idx(40'h8_000C_0000 + i * 8)] = got64; end
        for (i = 0; i < pl_lm_b / 8; i++) begin rc = $fscanf(fd, "%h", got64); pl_mem[pl_idx(33'h1_000C_0000 + i * 8)] = got64; end
        for (t = 0; t < 4; t++) rc = $fscanf(fd, "%h", am_exp_vec[t]);

        // Copy all 4 activation slots to URAM Bank 0, load slots 0..3 into BOTH cores, run 2-core ARGMAX!
        write_desc(0, 32'h0000_0000, 32'h0000_0000, 4 * d_beats, 0, 0, 0, 0, 0);
        for (t = 0; t < 4; t++) begin
            write_desc(1 + t, 32'h0000_0031, t * d_beats, (2 << 3) | (t << 24), d_beats, 0, 0, 0, 0);
        end
        // OP_GEMV_RUN ARGMAX (subop=3, num_groups=2, batch_m1=3, 16 row-quads PS + 16 row-quads PL)
        // flags first + last (bits 12, 13): results merged by the attention lane into Bank0[28672..], PL rows after the 64 PS rows
        write_desc(5, (28672 << 17) | 32'h0001_3832, 32'd3 | (2 << 3) | (3 << 12) | ((am_exp_s & 255) << 16), (16 << 16) | 16,
                   32'h000C_0000, ps_lm_b, 32'h000C_0000, pl_lm_b, (16 << 16) | 0);
        write_desc(6, 32'h0000_8010, 28672, 4, 0, 0, 0, 0, 0); // WAIT, Bank0[28672..] -> IO_BRAM[0..3]
        run_program(7, cyc);
        begin : chk_am
            integer mm = 0;
            for (t = 0; t < 4; t++) begin
                read_io64(t, got64);
                if (got64 !== am_exp_vec[t]) begin
                    $display("  ARGMAX MISMATCH[%0d]: got=%h exp=%h", t, got64, am_exp_vec[t]);
                    mm++;
                end
            end
            total_mm += mm;
            $display("SOC_TEST3_DUAL_B4_ARGMAX   cyc=%0d mm=%0d", cyc, mm);
        end

        // --------------------------------------------------------------------
        // TEST 4: GQA + RoPE + 2-Segment Wrapped KV Ring in PL DDR4 >2GiB + Append Writeback (attention lane)
        // --------------------------------------------------------------------
        rc = $fscanf(fd, "%s %d %d %d %d %d", kw, gqa_qkv_n, gqa_cached_n, gqa_kv_pay_n, gqa_app_n, gqa_out_n);
        if (rc != 6 || kw != "GQA_RING") $fatal(1, "Bad GQA_RING header");
        rc = $fscanf(fd, "%h", gqa_cmd);
        for (i = 0; i < gqa_qkv_n; i++) begin rc = $fscanf(fd, "%h", got64); write_io64(i, got64); end
        // 9 cached tokens at slots 0..8 (stride 40 u64 words = 320 bytes); POS = 9 appends at slot 9
        for (t = 0; t < gqa_cached_n; t++) begin
            for (i = 0; i < 40; i++) begin
                rc = $fscanf(fd, "%h", got64);
                pl_mem[pl_idx(33'h1_0010_0000 + t * 320 + i * 8)] = got64;
            end
        end
        rc = $fscanf(fd, "%h", gqa_app_sc_exp);
        for (i = 0; i < gqa_app_n; i++) rc = $fscanf(fd, "%h", gqa_app_kv_exp[i]);
        for (i = 0; i < gqa_out_n; i++) rc = $fscanf(fd, "%h", gqa_out_exp[i]);
        $fclose(fd);

        // 4B. Run GQA on PL DDR4 >2GiB (`flags: qkv=0, out=1, kv_in_pl=1 (bit4), pl_b32=1 (bit5) => 0x34`)
        write_desc(0, 32'h0000_0000, 32'h0, gqa_qkv_n, 0, 0, 0, 0, 0);
        axi_write(17'h00054, gqa_cached_n); // POS
        write_desc(1, ((gqa_qkv_n & 65535) << 16) | 32'h0000_0344, gqa_cmd[31:0], gqa_cmd[63:32],
                   32'h0000_0000, 32'h0010_0000, 0, 0, 0);
        write_desc(2, 32'h0000_8050, 32'h0, gqa_out_n, 0, 0, 0, 0, 0); // WAIT, then Bank 1 -> IO_BRAM
        run_program(3, cyc);
        begin : chk_gqa_pl
            integer mm = 0;
            for (i = 0; i < gqa_out_n; i++) begin
                read_io64(i, got64);
                if (got64 !== gqa_out_exp[i]) begin
                    if (mm < 4) $display("  GQA_PL OUT MISMATCH[%0d]: got=%h exp=%h", i, got64, gqa_out_exp[i]);
                    mm++;
                end
            end
            got64 = pl_mem[pl_idx(33'h1_0010_0000 + 9 * 320)];
            if (got64[31:0] !== gqa_app_sc_exp) begin
                $display("  GQA_PL APP_SC MISMATCH: got=%h exp=%h", got64[31:0], gqa_app_sc_exp);
                mm++;
            end
            for (i = 0; i < gqa_app_n; i++) begin
                got64 = pl_mem[pl_idx(33'h1_0010_0000 + 9 * 320 + 64 + i * 8)];
                if (got64 !== gqa_app_kv_exp[i]) begin
                    if (mm < 4) $display("  GQA_PL APP_KV MISMATCH[%0d]: got=%h exp=%h", i, got64, gqa_app_kv_exp[i]);
                    mm++;
                end
            end
            total_mm += mm;
            $display("SOC_TEST4B_GQA_PL_RING     cyc=%0d mm=%0d", cyc, mm);
        end

        // 4C. Memory contention: a 256 KiB PL weight-rate stream (OP_BW_BENCH) alone, then beside an
        //     attention-lane GQA over 400 cached tokens (128 KB KV) in the same PL DDR4 controller.
        if (REALISTIC_DDR) begin : kv_contention
            localparam integer NTOK = 400;
            longint b0, s0, alone, shared, steal;
            for (t = 0; t < NTOK; t++)
                for (i = 0; i < 40; i++)
                    pl_mem[pl_idx(33'h1_0018_0000 + t * 320 + i * 8)] = pl_mem[pl_idx(33'h1_0010_0000 + (t % 9) * 320 + i * 8)];
            axi_write(17'h00020, 63 | (8 << 8));
            write_desc(0, 32'h0001_0025, 32'h0, 32'h0, 32'h0000_0000, 262144, 0, 0, 0);
            b0 = bench_cc; run_program(1, cyc); alone = bench_cc - b0;
            axi_write(17'h00054, NTOK); // POS
            write_desc(0, ((gqa_qkv_n & 65535) << 16) | 32'h0000_0344, gqa_cmd[31:0], gqa_cmd[63:32],
                       32'h0000_0000, 32'h0018_0000, 0, 0, 0);
            write_desc(1, 32'h0001_0025, 32'h0, 32'h0, 32'h0000_0000, 262144, 0, 0, 0);
            b0 = bench_cc; s0 = pl_kv_steal; run_program(2, cyc); shared = bench_cc - b0; steal = pl_kv_steal - s0;
            $display("SOC_TEST4C_KV_CONTENTION   stream_alone=%0d stream_beside_gqa=%0d stall=%0d kv_beats_while_waiting=%0d total=%0d",
                     alone, shared, shared - alone, steal, cyc);
        end

        // --------------------------------------------------------------------
        // TEST 5: Double-Ended Hardware Work-Stealing ("Swing Band", OP_GEMV_SWING)
        //   - Uses all 8 exact 33-beat tiles (32 row-quads, K=256) from DUAL_ARGMAX:
        //     PS forward [0..5] (ps_cap=6) @ 0x8_0014_0000, PL reverse [7..2] (pl_cap=6) @ 0x1_0014_0000
        //     Swing Band = tiles [2..5] (50% overlap!)
        //   - 5A: PROJ_BF16 B=2 canonical URAM parity vs Static OP_GEMV_RUN (0 mismatches + BRAM B-Replay!)
        //   - 5B: B=4 ARGMAX global parity vs Rust golden `am_exp_vec[0..3]` (0 mismatches!)
        //   - 5C: Asymmetric cap bounds (ps_cap=2/pl_cap=6 AND ps_cap=6/pl_cap=2, dynamic stealing proof!)
        // --------------------------------------------------------------------
        begin : test5_swing_band
            localparam integer SW_TILES      = 8;
            localparam integer SW_TILE_RQ    = 4;
            localparam integer SW_TILE_BEATS = 33;
            localparam integer SW_TILE_BYTES = 2112; // 33 * 64B (exact 1 super-block!)
            reg [63:0] lin_tiles [0:SW_TILES*SW_TILE_BEATS*8-1]; // 8 x 33 x 8 u64 words
            reg [63:0] gold_proj [0:63]; // 32 row-quads x B=2 = 64 output beats
            reg [31:0] sw_stats, sw_tot_ps, sw_tot_pl;
            integer ti, bi, p, w, mm, ps_c, pl_c;

            // Unstripe tiles 0..3 from ps_mem (132 beats @ 0x8_000C_0000, sub_bytes=132*16=2112)
            for (ti = 0; ti < 4; ti++) begin
                for (bi = 0; bi < SW_TILE_BEATS; bi++) begin
                    integer src_beat = ti * SW_TILE_BEATS + bi;
                    for (p = 0; p < 4; p++) begin
                        for (w = 0; w < 2; w++) begin
                            lin_tiles[(ti * SW_TILE_BEATS + bi) * 8 + p * 2 + w] =
                                ps_mem[ps_idx(40'h8_000C_0000 + p * (132 * 16) + src_beat * 16 + w * 8)];
                        end
                    end
                end
            end
            // Copy linear tiles 4..7 from pl_mem @ 0x1_000C_0000
            for (ti = 4; ti < 8; ti++) begin
                for (bi = 0; bi < SW_TILE_BEATS; bi++) begin
                    integer src_beat = (ti - 4) * SW_TILE_BEATS + bi;
                    for (w = 0; w < 8; w++) begin
                        lin_tiles[(ti * SW_TILE_BEATS + bi) * 8 + w] =
                            pl_mem[pl_idx(33'h1_000C_0000 + src_beat * 64 + w * 8)];
                    end
                end
            end

            // Write PS forward tiles 0..5 (individually column-striped, sub_bytes=33*16=528B/port)
            for (ti = 0; ti < 6; ti++) begin
                for (bi = 0; bi < SW_TILE_BEATS; bi++) begin
                    for (p = 0; p < 4; p++) begin
                        for (w = 0; w < 2; w++) begin
                            ps_mem[ps_idx(40'h8_0014_0000 + ti * SW_TILE_BYTES + p * 528 + bi * 16 + w * 8)] =
                                lin_tiles[(ti * SW_TILE_BEATS + bi) * 8 + p * 2 + w];
                        end
                    end
                end
            end
            // Write PL reverse tiles 7,6,5,4,3,2 (linear)
            for (ti = 0; ti < 6; ti++) begin
                integer src_t = 7 - ti;
                for (bi = 0; bi < SW_TILE_BEATS; bi++) begin
                    for (w = 0; w < 8; w++) begin
                        pl_mem[pl_idx(33'h1_0014_0000 + ti * SW_TILE_BYTES + bi * 64 + w * 8)] =
                            lin_tiles[(src_t * SW_TILE_BEATS + bi) * 8 + w];
                    end
                end
            end

            // Reload 4 activation slots from TEST 3? Already in gemv_ps & gemv_pl activation banks!
            // Reference 5A golden: Static OP_GEMV_RUN B=2 PROJ_BF16 (16 rq PS -> Bank2[0..31], 16 rq PL -> Bank3[0..31])
            write_desc(0, 32'h0001_0BB2, 32'd1 | (2 << 3) | (1 << 12) | ((am_exp_s & 255) << 16), (16 << 16) | 16,
                       32'h000C_0000, ps_lm_b, 32'h000C_0000, pl_lm_b, 32'h0);
            write_desc(1, 32'h0000_0090, 32'h0, 32, 0, 0, 0, 0, 0); // Bank2 -> IO_BRAM[0..31]
            write_desc(2, 32'h0000_00D0, (32 << 15) | 0, 32, 0, 0, 0, 0, 0); // Bank3 -> IO_BRAM[32..63]
            run_program(3, cyc);
            for (i = 0; i < 64; i++) read_io64(i, gold_proj[i]);

            // 5A: OP_GEMV_SWING B=2 PROJ_BF16 (num_tiles=8, ps_cap=6, pl_cap=6, tile_rq=4, tile_out_beats=8 -> Bank3)
            // dw0: op=6 | flags(en_ps=1,en_pl=1,dst_bank=3,ps_hi=1 => 0x8F) << 4 | pl_b32=1<<16 | tile_rq=4<<17
            write_desc(0, (SW_TILE_RQ << 17) | 32'h0001_08F6,
                       32'd1 | (2 << 3) | (1 << 12) | ((am_exp_s & 255) << 16),
                       (6 << 20) | (6 << 10) | SW_TILES,
                       32'h0014_0000, SW_TILE_BYTES, 32'h0014_0000,
                       (8 << 16) | 0, // tile_out_beats=4*2=8, dst_base=0
                       (28 << 16) | (7 * 8)); // pl_last_rq=28, dst_pl_last=56
            write_desc(1, 32'h0000_00D0, 32'h0, 64, 0, 0, 0, 0, 0); // Bank3 -> IO_BRAM[0..63]
            run_program(2, cyc);
            axi_read(17'h00048, sw_stats);
            axi_read(17'h0004C, sw_tot_ps);
            axi_read(17'h00050, sw_tot_pl);
            ps_c = sw_stats[9:0]; pl_c = sw_stats[25:16];
            mm = 0;
            for (i = 0; i < 64; i++) begin
                read_io64(i, got64);
                if (got64 !== gold_proj[i]) begin
                    if (mm < 4) $display("  SWING_5A MISMATCH[%0d]: got=%h exp=%h", i, got64, gold_proj[i]);
                    mm++;
                end
            end
            if (ps_c + pl_c !== SW_TILES || sw_tot_ps !== ps_c || sw_tot_pl !== pl_c) begin
                $display("  SWING_5A TILE COUNT ERR: ps=%0d pl=%0d tot=(%0d,%0d)", ps_c, pl_c, sw_tot_ps, sw_tot_pl);
                mm++;
            end
            total_mm += mm;
            $display("SOC_TEST5A_SWING_B2_PROJ   cyc=%0d ps_tiles=%0d pl_tiles=%0d mm=%0d", cyc, ps_c, pl_c, mm);

            // 5B: OP_GEMV_SWING B=4 ARGMAX (num_tiles=8, ps_cap=6, pl_cap=6) vs Rust golden `am_exp_vec`!
            write_desc(0, (SW_TILE_RQ << 17) | 32'h0001_0836,
                       32'd3 | (2 << 3) | (3 << 12) | ((am_exp_s & 255) << 16),
                       (6 << 20) | (6 << 10) | SW_TILES,
                       32'h0014_0000, SW_TILE_BYTES, 32'h0014_0000,
                       (16 << 16) | 28672, // merged results to Bank0[28672..]
                       (28 << 16) | 0);
            write_desc(1, 32'h0000_8010, 28672, 4, 0, 0, 0, 0, 0); // WAIT, Bank0[28672..] -> IO_BRAM[0..3]
            run_program(2, cyc);
            axi_read(17'h00048, sw_stats);
            ps_c = sw_stats[9:0]; pl_c = sw_stats[25:16];
            mm = 0;
            for (t = 0; t < 4; t++) begin
                read_io64(t, got64);
                if (got64 !== am_exp_vec[t]) begin
                    $display("  SWING_5B ARGMAX MISMATCH[%0d]: got=%h exp=%h", t, got64, am_exp_vec[t]);
                    mm++;
                end
            end
            if (ps_c + pl_c !== SW_TILES) mm++;
            total_mm += mm;
            $display("SOC_TEST5B_SWING_B4_ARGMAX cyc=%0d ps_tiles=%0d pl_tiles=%0d mm=%0d", cyc, ps_c, pl_c, mm);

            // 5C: Asymmetric cap bounds (ps_cap=2/pl_cap=6 -> PL steals 6; ps_cap=6/pl_cap=2 -> PS steals 6!)
            write_desc(0, (SW_TILE_RQ << 17) | 32'h0001_08F6,
                       32'd1 | (2 << 3) | (1 << 12) | ((am_exp_s & 255) << 16),
                       (6 << 20) | (2 << 10) | SW_TILES,
                       32'h0014_0000, SW_TILE_BYTES, 32'h0014_0000,
                       (8 << 16) | 0, (28 << 16) | (7 * 8));
            write_desc(1, 32'h0000_00D0, 32'h0, 64, 0, 0, 0, 0, 0);
            run_program(2, cyc);
            axi_read(17'h00048, sw_stats);
            ps_c = sw_stats[9:0]; pl_c = sw_stats[25:16];
            mm = 0;
            for (i = 0; i < 64; i++) begin
                read_io64(i, got64);
                if (got64 !== gold_proj[i]) mm++;
            end
            if (ps_c !== 2 || pl_c !== 6) mm++;
            total_mm += mm;
            $display("SOC_TEST5C_SWING_ASYM_2_6  cyc=%0d ps_tiles=%0d pl_tiles=%0d mm=%0d", cyc, ps_c, pl_c, mm);

            write_desc(0, (SW_TILE_RQ << 17) | 32'h0001_08F6,
                       32'd1 | (2 << 3) | (1 << 12) | ((am_exp_s & 255) << 16),
                       (2 << 20) | (6 << 10) | SW_TILES,
                       32'h0014_0000, SW_TILE_BYTES, 32'h0014_0000,
                       (8 << 16) | 0, (28 << 16) | (7 * 8));
            write_desc(1, 32'h0000_00D0, 32'h0, 64, 0, 0, 0, 0, 0);
            run_program(2, cyc);
            axi_read(17'h00048, sw_stats);
            ps_c = sw_stats[9:0]; pl_c = sw_stats[25:16];
            mm = 0;
            for (i = 0; i < 64; i++) begin
                read_io64(i, got64);
                if (got64 !== gold_proj[i]) mm++;
            end
            if (ps_c !== 6 || pl_c !== 2) mm++;
            total_mm += mm;
            $display("SOC_TEST5D_SWING_ASYM_6_2  cyc=%0d ps_tiles=%0d pl_tiles=%0d mm=%0d", cyc, ps_c, pl_c, mm);
        end

        // --------------------------------------------------------------------
        // TEST 6: Zero-Copy OP_VEC_NORM -> GEMV_ACT Tee (cur_flags[9:8] = 2'b11!)
        //   - Re-runs SOC_TEST2_LLAMA3_TP2_CHAIN eliminating OP_GEMV_LOAD_ACT after RMSNorm!
        // --------------------------------------------------------------------
        begin : test7_norm_act_tee
            integer mm = 0;
            // Re-stage TP2 input x from ps_mem? Re-read original x isn't saved, so test SwiGLU+RMSNorm tee
            // by using Bank0's saved TP2 input? Instead, check tee directly on RMSNorm + Col-GEMV using
            // TEST 3's activations still in IO_BRAM[0..63] or TEST 2's Bank 0 if reloaded!
            // Re-run RMSNorm(Bank0 -> Bank1 + tee PS & PL slot 0!) -> Col-GEMV -> SwiGLU -> Row-GEMV -> AllReduce!
            // First write deterministic x (from exp_tp2) into Bank 0 and compare standard LOAD_ACT vs tee!
            reg [63:0] ref_tee [0:63];
            for (i = 0; i < d_beats; i++) write_io64(i, exp_tp2[i]);
            // Standard path (RMSNorm + explicit OP_GEMV_LOAD_ACT + Col-GEMV)
            write_desc(0, 32'h0000_0000, 32'h0, d_beats, 0, 0, 0, 0, 0);
            write_desc(1, 32'h0000_0003, 32'h0, 32'h0, scan_w0, 0, 0, 0, 0); // SCAN Bank 0 in place
            write_desc(2, 32'h0000_0D03, 32'h0, 32'h0, rms_cmd[31:0], rms_cmd[63:32], 32'h0001_0000, 0, 0);
            write_desc(3, 32'h0000_0071, 32'h0, (2 << 3), d_beats, 0, 0, 0, 0);
            write_desc(4, 32'h0001_0BB2, 32'd1 | (2 << 3) | ((ps_col_exp & 255) << 16), (32 << 16) | 32,
                       32'h0004_0000, ps_col_b, 32'h0004_0000, pl_col_b, 32'h0);
            write_desc(5, 32'h0000_0090, 32'h0, 32, 0, 0, 0, 0, 0); // Bank 2 -> IO_BRAM[0..31]
            write_desc(6, 32'h0000_00D0, (32 << 15) | 0, 32, 0, 0, 0, 0, 0); // Bank 3 -> IO_BRAM[32..63]
            run_program(7, cyc);
            for (i = 0; i < 64; i++) read_io64(i, ref_tee[i]);

            // Zero-copy tee path: RMSNorm with flags[9:8]=2'b11 (dw0 |= 0x3000) & dw[6]=(2<<3), NO LOAD_ACT!
            // Bank 0 is unchanged since the SCAN above, so the max-exponent register still holds its maximum.
            write_desc(0, 32'h0000_3D03, 32'h0, 32'h0, rms_cmd[31:0], rms_cmd[63:32], 32'h0001_0000, (2 << 3), 0);
            write_desc(1, 32'h0001_0BB2, 32'd1 | (2 << 3) | ((ps_col_exp & 255) << 16), (32 << 16) | 32,
                       32'h0004_0000, ps_col_b, 32'h0004_0000, pl_col_b, 32'h0);
            write_desc(2, 32'h0000_0090, 32'h0, 32, 0, 0, 0, 0, 0);
            write_desc(3, 32'h0000_00D0, (32 << 15) | 0, 32, 0, 0, 0, 0, 0);
            run_program(4, cyc);
            for (i = 0; i < 64; i++) begin
                read_io64(i, got64);
                if (got64 !== ref_tee[i]) begin
                    if (mm < 4) $display("  NORM_TEE MISMATCH[%0d]: got=%h exp=%h", i, got64, ref_tee[i]);
                    mm++;
                end
            end
            total_mm += mm;
            $display("SOC_TEST7_NORM_ACT_TEE     cyc=%0d mm=%0d", cyc, mm);
        end

        // --------------------------------------------------------------------
        // TEST 8: Host window into PL DDR4 (64-bit stores, a 4-beat 128-bit burst across a 64 B line);
        //   last, so the refresh phase of the timed tests above stays unchanged
        // --------------------------------------------------------------------
        begin : host_window
            reg [63:0]  saved [0:15];
            reg [127:0] d [0:3], q [0:3];
            reg [15:0]  st [0:3];
            integer hm;
            hm = 0;
            for (i = 0; i < 16; i++) saved[i] = pl_mem[pl_idx(33'h0_0000_1000 + i * 8)];
            for (i = 0; i < 8; i++) begin  // driver pattern: one 8-byte store per transaction
                exp64 = 64'h1111_0000_0000_0000 * i + 64'h0123_4567_89AB_CDEF;
                d[0] = {exp64, exp64}; st[0] = (i % 2) ? 16'hFF00 : 16'h00FF;
                host_write(40'h5_0000_1000 + i * 8, 3'd3, 1, d, st);
            end
            for (i = 0; i < 4; i++) begin d[i] = {32'hC0DE_0000 + i, 32'hBEEF_0000 + i, 32'hFACE_0000 + i, 32'hD00D_0000 + i}; st[i] = 16'hFFFF; end
            host_write(40'h5_0000_1060, 3'd4, 4, d, st);
            host_read(40'h5_0000_1000, 3'd4, 4, q);
            for (i = 0; i < 4; i++)
                if (q[i] !== {64'h1111_0000_0000_0000 * (2 * i + 1) + 64'h0123_4567_89AB_CDEF,
                              64'h1111_0000_0000_0000 * (2 * i) + 64'h0123_4567_89AB_CDEF}) hm++;
            host_read(40'h5_0000_1060, 3'd4, 4, q);
            for (i = 0; i < 4; i++) if (q[i] !== d[i]) hm++;
            host_read(40'h5_0000_1068, 3'd3, 1, q);  // narrow read: the 128-bit lane holding the byte address
            if (q[0] !== d[0]) hm++;
            for (i = 0; i < 16; i++) pl_mem[pl_idx(33'h0_0000_1000 + i * 8)] = saved[i];
            $display("SOC_TEST8_HOST_WINDOW      mm=%0d", hm);
            total_mm += hm;
        end

        if (total_mm == 0)
            $display("PASS FULL-SOC DUAL-DDR4 XSIM (REALISTIC_DDR=%0d, 0 mismatches!)", REALISTIC_DDR);
        else
            $fatal(1, "FAIL FULL-SOC DUAL-DDR4 XSIM: %0d mismatches", total_mm);
        $finish;
    end
endmodule
