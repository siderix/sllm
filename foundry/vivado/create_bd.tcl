# Vivado 2025.2 Block Design script for SLLM on AMD RFSoC 4x2.
set script_dir [file dirname [file normalize [info script]]]
set foundry_root [file normalize "$script_dir/.."]
set design_name sllm_rfsoc4x2
proc siderix_bd_object {command name} {
  set objects [$command -quiet $name]
  if {[llength $objects] != 1} {error "expected one $command endpoint: $name"}
  return $objects
}
create_bd_design $design_name
current_bd_design $design_name
if {[package vcompare [version -short] {2022.1}] < 0} {
  error "board requires Vivado 2022.1 or newer; running [version -short]"
}
set required_ips [list {siderix.io:siderix:sllm_ctl:1.0} {siderix.io:siderix:sllm_gemv_512:1.0} {siderix.io:siderix:sllm_gqa_rope:1.0} {siderix.io:siderix:sllm_vec_norm:1.0} {xilinx.com:ip:clk_wiz:6.0} {xilinx.com:ip:ddr4:2.2} {xilinx.com:ip:proc_sys_reset:5.0} {xilinx.com:ip:smartconnect:1.0} {xilinx.com:ip:util_ds_buf:2.2} {xilinx.com:ip:util_vector_logic:2.0} {xilinx.com:ip:xlconstant:1.1} {xilinx.com:ip:zynq_ultra_ps_e:3.5}]
set missing_ips [list]
foreach ip_vlnv $required_ips {
  if {[get_ipdefs -all $ip_vlnv] eq ""} { lappend missing_ips $ip_vlnv }
}
if {[llength $missing_ips] != 0} { error "Missing IP definitions: $missing_ips" }
set ddr4_pl [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:ddr4_rtl:1.0 ddr4_pl]
set sys_clk_ddr4 [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 sys_clk_ddr4]
set_property -dict [list \
  CONFIG.FREQ_HZ {200000000} \
] $sys_clk_ddr4
set c_clk_mmcm_200 [create_bd_cell -type ip -vlnv xilinx.com:ip:clk_wiz:6.0 c_clk_mmcm_200]
set clk_mmcm_reset [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 clk_mmcm_reset]
set ctl [create_bd_cell -type ip -vlnv siderix.io:siderix:sllm_ctl:1.0 ctl]
set ctrl_ic [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 ctrl_ic]
set ddr4_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4:2.2 ddr4_0]
set ddr4_rst [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 ddr4_rst]
set ddr4_sys_rst_inv [create_bd_cell -type ip -vlnv xilinx.com:ip:util_vector_logic:2.0 ddr4_sys_rst_inv]
set fabric [create_bd_cell -type module -reference sllm_fabric fabric]
set gemv_pl [create_bd_cell -type ip -vlnv siderix.io:siderix:sllm_gemv_512:1.0 gemv_pl]
set gemv_ps [create_bd_cell -type ip -vlnv siderix.io:siderix:sllm_gemv_512:1.0 gemv_ps]
set gqa [create_bd_cell -type ip -vlnv siderix.io:siderix:sllm_gqa_rope:1.0 gqa]
set locked_const [create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 locked_const]
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 ps]
set util_ds_buf_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf:2.2 util_ds_buf_0]
set util_ds_buf_1 [create_bd_cell -type ip -vlnv xilinx.com:ip:util_ds_buf:2.2 util_ds_buf_1]
set vec_norm [create_bd_cell -type ip -vlnv siderix.io:siderix:sllm_vec_norm:1.0 vec_norm]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset 1} [get_bd_cells ps]
set_property -dict [list \
  CONFIG.CLKIN1_JITTER_PS {50.0} \
  CONFIG.CLKOUT1_REQUESTED_OUT_FREQ {200.000} \
  CONFIG.MMCM_CLKFBOUT_MULT_F {6.000} \
  CONFIG.MMCM_CLKIN1_PERIOD {5.000} \
  CONFIG.MMCM_CLKOUT0_DIVIDE_F {6.000} \
  CONFIG.PRIM_IN_FREQ {200.000} \
  CONFIG.PRIM_SOURCE {No_buffer} \
  CONFIG.RESET_PORT {reset} \
  CONFIG.RESET_TYPE {ACTIVE_HIGH} \
] $c_clk_mmcm_200
set_property -dict [list \
  CONFIG.C_OPERATION {not} \
  CONFIG.C_SIZE {1} \
] $clk_mmcm_reset
set_property -dict [list \
  CONFIG.NUM_MI {1} \
  CONFIG.NUM_SI {1} \
] $ctrl_ic
set_property -dict [list \
  CONFIG.C0.BANK_GROUP_WIDTH {1} \
  CONFIG.C0.DDR4_AxiAddressWidth {33} \
  CONFIG.C0.DDR4_AxiDataWidth {512} \
  CONFIG.C0.DDR4_AxiIDWidth {2} \
  CONFIG.C0.DDR4_CasLatency {17} \
  CONFIG.C0.DDR4_CasWriteLatency {12} \
  CONFIG.C0.DDR4_DataWidth {64} \
  CONFIG.C0.DDR4_InputClockPeriod {4998} \
  CONFIG.C0.DDR4_Mem_Add_Map {ROW_COLUMN_BANK} \
  CONFIG.C0.DDR4_MemoryPart {MT40A1G16RC-062E} \
  CONFIG.C0.DDR4_MemoryType {Components} \
  CONFIG.C0.DDR4_TimePeriod {833} \
  CONFIG.System_Clock {No_Buffer} \
] $ddr4_0
set_property -dict [list \
  CONFIG.C_OPERATION {not} \
  CONFIG.C_SIZE {1} \
] $ddr4_sys_rst_inv
set_property -dict [list \
  CONFIG.CONST_VAL {1} \
  CONFIG.CONST_WIDTH {1} \
] $locked_const
set_property -dict [list \
  CONFIG.PSU__FPGA_PL0_ENABLE {0} \
  CONFIG.PSU__SAXIGP0__DATA_WIDTH {128} \
  CONFIG.PSU__SAXIGP2__DATA_WIDTH {128} \
  CONFIG.PSU__SAXIGP4__DATA_WIDTH {128} \
  CONFIG.PSU__SAXIGP5__DATA_WIDTH {128} \
  CONFIG.PSU__USE__M_AXI_GP0 {1} \
  CONFIG.PSU__USE__M_AXI_GP1 {1} \
  CONFIG.PSU__USE__M_AXI_GP2 {0} \
  CONFIG.PSU__USE__S_AXI_GP0 {1} \
  CONFIG.PSU__USE__S_AXI_GP1 {0} \
  CONFIG.PSU__USE__S_AXI_GP2 {1} \
  CONFIG.PSU__USE__S_AXI_GP3 {0} \
  CONFIG.PSU__USE__S_AXI_GP4 {1} \
  CONFIG.PSU__USE__S_AXI_GP5 {1} \
] $ps
set_property -dict [list \
  CONFIG.C_BUF_TYPE {IBUFDS} \
] $util_ds_buf_0
set_property -dict [list \
  CONFIG.C_BUF_TYPE {BUFG} \
] $util_ds_buf_1
connect_bd_intf_net -intf_net sys_clk_ddr4_to_util_ds_buf_0_CLK_IN_D [siderix_bd_object get_bd_intf_ports sys_clk_ddr4] [siderix_bd_object get_bd_intf_pins util_ds_buf_0/CLK_IN_D]
connect_bd_intf_net -intf_net ddr4_0_C0_DDR4_to_ddr4_pl [siderix_bd_object get_bd_intf_pins ddr4_0/C0_DDR4] [siderix_bd_object get_bd_intf_ports ddr4_pl]
connect_bd_intf_net -intf_net ps_M_AXI_HPM0_FPD_to_ctrl_ic_S00_AXI [siderix_bd_object get_bd_intf_pins ps/M_AXI_HPM0_FPD] [siderix_bd_object get_bd_intf_pins ctrl_ic/S00_AXI]
connect_bd_intf_net -intf_net ctrl_ic_M00_AXI_to_fabric_s_axi_ctrl [siderix_bd_object get_bd_intf_pins ctrl_ic/M00_AXI] [siderix_bd_object get_bd_intf_pins fabric/s_axi_ctrl]
connect_bd_intf_net -intf_net ps_M_AXI_HPM1_FPD_to_fabric_s_axi_host [siderix_bd_object get_bd_intf_pins ps/M_AXI_HPM1_FPD] [siderix_bd_object get_bd_intf_pins fabric/s_axi_host]
connect_bd_intf_net -intf_net fabric_m_axi_hp0_to_ps_S_AXI_HP0_FPD [siderix_bd_object get_bd_intf_pins fabric/m_axi_hp0] [siderix_bd_object get_bd_intf_pins ps/S_AXI_HP0_FPD]
connect_bd_intf_net -intf_net fabric_m_axi_hp1_to_ps_S_AXI_HPC0_FPD [siderix_bd_object get_bd_intf_pins fabric/m_axi_hp1] [siderix_bd_object get_bd_intf_pins ps/S_AXI_HPC0_FPD]
connect_bd_intf_net -intf_net fabric_m_axi_hp2_to_ps_S_AXI_HP2_FPD [siderix_bd_object get_bd_intf_pins fabric/m_axi_hp2] [siderix_bd_object get_bd_intf_pins ps/S_AXI_HP2_FPD]
connect_bd_intf_net -intf_net fabric_m_axi_hp3_to_ps_S_AXI_HP3_FPD [siderix_bd_object get_bd_intf_pins fabric/m_axi_hp3] [siderix_bd_object get_bd_intf_pins ps/S_AXI_HP3_FPD]
connect_bd_intf_net -intf_net fabric_m_axi_mig_to_ddr4_0_C0_DDR4_S_AXI [siderix_bd_object get_bd_intf_pins fabric/m_axi_mig] [siderix_bd_object get_bd_intf_pins ddr4_0/C0_DDR4_S_AXI]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_ps_cmd_to_gemv_ps_s_axis_cmd [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_ps_cmd] [siderix_bd_object get_bd_intf_pins gemv_ps/s_axis_cmd]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_ps_act_to_gemv_ps_s_axis_act [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_ps_act] [siderix_bd_object get_bd_intf_pins gemv_ps/s_axis_act]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_ps_w_lo_to_gemv_ps_s_axis_w_lo [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_ps_w_lo] [siderix_bd_object get_bd_intf_pins gemv_ps/s_axis_w_lo]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_ps_w_hi_to_gemv_ps_s_axis_w_hi [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_ps_w_hi] [siderix_bd_object get_bd_intf_pins gemv_ps/s_axis_w_hi]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_ps_scale_to_gemv_ps_s_axis_scale [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_ps_scale] [siderix_bd_object get_bd_intf_pins gemv_ps/s_axis_scale]
connect_bd_intf_net -intf_net gemv_ps_m_axis_out_to_fabric_s_axis_gemv_ps_out [siderix_bd_object get_bd_intf_pins gemv_ps/m_axis_out] [siderix_bd_object get_bd_intf_pins fabric/s_axis_gemv_ps_out]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_pl_cmd_to_gemv_pl_s_axis_cmd [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_pl_cmd] [siderix_bd_object get_bd_intf_pins gemv_pl/s_axis_cmd]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_pl_act_to_gemv_pl_s_axis_act [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_pl_act] [siderix_bd_object get_bd_intf_pins gemv_pl/s_axis_act]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_pl_w_lo_to_gemv_pl_s_axis_w_lo [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_pl_w_lo] [siderix_bd_object get_bd_intf_pins gemv_pl/s_axis_w_lo]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_pl_w_hi_to_gemv_pl_s_axis_w_hi [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_pl_w_hi] [siderix_bd_object get_bd_intf_pins gemv_pl/s_axis_w_hi]
connect_bd_intf_net -intf_net fabric_m_axis_gemv_pl_scale_to_gemv_pl_s_axis_scale [siderix_bd_object get_bd_intf_pins fabric/m_axis_gemv_pl_scale] [siderix_bd_object get_bd_intf_pins gemv_pl/s_axis_scale]
connect_bd_intf_net -intf_net gemv_pl_m_axis_out_to_fabric_s_axis_gemv_pl_out [siderix_bd_object get_bd_intf_pins gemv_pl/m_axis_out] [siderix_bd_object get_bd_intf_pins fabric/s_axis_gemv_pl_out]
connect_bd_intf_net -intf_net fabric_m_axis_norm_cmd_to_vec_norm_s_axis_cmd [siderix_bd_object get_bd_intf_pins fabric/m_axis_norm_cmd] [siderix_bd_object get_bd_intf_pins vec_norm/s_axis_cmd]
connect_bd_intf_net -intf_net fabric_m_axis_norm_a_to_vec_norm_s_axis_a [siderix_bd_object get_bd_intf_pins fabric/m_axis_norm_a] [siderix_bd_object get_bd_intf_pins vec_norm/s_axis_a]
connect_bd_intf_net -intf_net fabric_m_axis_norm_b_to_vec_norm_s_axis_b [siderix_bd_object get_bd_intf_pins fabric/m_axis_norm_b] [siderix_bd_object get_bd_intf_pins vec_norm/s_axis_b]
connect_bd_intf_net -intf_net vec_norm_m_axis_out_to_fabric_s_axis_norm_out [siderix_bd_object get_bd_intf_pins vec_norm/m_axis_out] [siderix_bd_object get_bd_intf_pins fabric/s_axis_norm_out]
connect_bd_intf_net -intf_net fabric_m_axis_gqa_qkv_to_gqa_s_axis_qkv [siderix_bd_object get_bd_intf_pins fabric/m_axis_gqa_qkv] [siderix_bd_object get_bd_intf_pins gqa/s_axis_qkv]
connect_bd_intf_net -intf_net fabric_m_axis_attn_desc_to_ctl_s_axis_desc [siderix_bd_object get_bd_intf_pins fabric/m_axis_attn_desc] [siderix_bd_object get_bd_intf_pins ctl/s_axis_desc]
connect_bd_intf_net -intf_net fabric_m_axis_attn_res_to_ctl_s_axis_res [siderix_bd_object get_bd_intf_pins fabric/m_axis_attn_res] [siderix_bd_object get_bd_intf_pins ctl/s_axis_res]
connect_bd_intf_net -intf_net ctl_m_axis_gqa_cmd_to_gqa_s_axis_cmd [siderix_bd_object get_bd_intf_pins ctl/m_axis_gqa_cmd] [siderix_bd_object get_bd_intf_pins gqa/s_axis_cmd]
connect_bd_intf_net -intf_net ctl_m_axis_ra_cmd_to_fabric_s_axis_attn_ra_cmd [siderix_bd_object get_bd_intf_pins ctl/m_axis_ra_cmd] [siderix_bd_object get_bd_intf_pins fabric/s_axis_attn_ra_cmd]
connect_bd_intf_net -intf_net ctl_m_axis_kv_cmd_to_fabric_s_axis_attn_kv_cmd [siderix_bd_object get_bd_intf_pins ctl/m_axis_kv_cmd] [siderix_bd_object get_bd_intf_pins fabric/s_axis_attn_kv_cmd]
connect_bd_intf_net -intf_net fabric_m_axis_attn_kv_to_ctl_s_axis_kv [siderix_bd_object get_bd_intf_pins fabric/m_axis_attn_kv] [siderix_bd_object get_bd_intf_pins ctl/s_axis_kv]
connect_bd_intf_net -intf_net ctl_m_axis_kv_to_gqa_s_axis_kv [siderix_bd_object get_bd_intf_pins ctl/m_axis_kv] [siderix_bd_object get_bd_intf_pins gqa/s_axis_kv]
connect_bd_intf_net -intf_net ctl_m_axis_kv_scale_to_gqa_s_axis_kv_scale [siderix_bd_object get_bd_intf_pins ctl/m_axis_kv_scale] [siderix_bd_object get_bd_intf_pins gqa/s_axis_kv_scale]
connect_bd_intf_net -intf_net gqa_m_axis_kv_append_to_ctl_s_axis_app [siderix_bd_object get_bd_intf_pins gqa/m_axis_kv_append] [siderix_bd_object get_bd_intf_pins ctl/s_axis_app]
connect_bd_intf_net -intf_net gqa_m_axis_kv_append_scale_to_ctl_s_axis_app_scale [siderix_bd_object get_bd_intf_pins gqa/m_axis_kv_append_scale] [siderix_bd_object get_bd_intf_pins ctl/s_axis_app_scale]
connect_bd_intf_net -intf_net ctl_m_axis_app_cmd_to_fabric_s_axis_attn_app_cmd [siderix_bd_object get_bd_intf_pins ctl/m_axis_app_cmd] [siderix_bd_object get_bd_intf_pins fabric/s_axis_attn_app_cmd]
connect_bd_intf_net -intf_net ctl_m_axis_app_to_fabric_s_axis_attn_app [siderix_bd_object get_bd_intf_pins ctl/m_axis_app] [siderix_bd_object get_bd_intf_pins fabric/s_axis_attn_app]
connect_bd_intf_net -intf_net gqa_m_axis_out_to_ctl_s_axis_out [siderix_bd_object get_bd_intf_pins gqa/m_axis_out] [siderix_bd_object get_bd_intf_pins ctl/s_axis_out]
connect_bd_intf_net -intf_net ctl_m_axis_uram_w_to_fabric_s_axis_attn_uram_w [siderix_bd_object get_bd_intf_pins ctl/m_axis_uram_w] [siderix_bd_object get_bd_intf_pins fabric/s_axis_attn_uram_w]
connect_bd_intf_net -intf_net ctl_m_axis_done_to_fabric_s_axis_attn_done [siderix_bd_object get_bd_intf_pins ctl/m_axis_done] [siderix_bd_object get_bd_intf_pins fabric/s_axis_attn_done]
connect_bd_net -net ps_pl_resetn0 [siderix_bd_object get_bd_pins ps/pl_resetn0] [siderix_bd_object get_bd_pins clk_mmcm_reset/Op1]
connect_bd_net -net fabric_locked [siderix_bd_object get_bd_pins locked_const/dout] [siderix_bd_object get_bd_pins ddr4_rst/dcm_locked]
connect_bd_net -net ddr4_ref_ibuf [siderix_bd_object get_bd_pins util_ds_buf_0/IBUF_OUT] [siderix_bd_object get_bd_pins util_ds_buf_1/BUFG_I]
connect_bd_net -net ddr4_ref_bufg [siderix_bd_object get_bd_pins util_ds_buf_1/BUFG_O] [siderix_bd_object get_bd_pins c_clk_mmcm_200/clk_in1] [siderix_bd_object get_bd_pins ddr4_0/c0_sys_clk_i]
connect_bd_net -net ddr4_mmcm_rst [siderix_bd_object get_bd_pins clk_mmcm_reset/Res] [siderix_bd_object get_bd_pins c_clk_mmcm_200/reset]
connect_bd_net -net ddr4_mmcm_locked [siderix_bd_object get_bd_pins c_clk_mmcm_200/locked] [siderix_bd_object get_bd_pins ddr4_sys_rst_inv/Op1]
connect_bd_net -net ddr4_sys_rst [siderix_bd_object get_bd_pins ddr4_sys_rst_inv/Res] [siderix_bd_object get_bd_pins ddr4_0/sys_rst]
connect_bd_net -net ddr4_ui_clk [siderix_bd_object get_bd_pins ddr4_0/c0_ddr4_ui_clk] [siderix_bd_object get_bd_pins ddr4_rst/slowest_sync_clk] [siderix_bd_object get_bd_pins ps/maxihpm0_fpd_aclk] [siderix_bd_object get_bd_pins ps/maxihpm1_fpd_aclk] [siderix_bd_object get_bd_pins ps/saxihp0_fpd_aclk] [siderix_bd_object get_bd_pins ps/saxihpc0_fpd_aclk] [siderix_bd_object get_bd_pins ps/saxihp2_fpd_aclk] [siderix_bd_object get_bd_pins ps/saxihp3_fpd_aclk] [siderix_bd_object get_bd_pins ctrl_ic/aclk] [siderix_bd_object get_bd_pins fabric/clk] [siderix_bd_object get_bd_pins gemv_ps/clk] [siderix_bd_object get_bd_pins gemv_pl/clk] [siderix_bd_object get_bd_pins vec_norm/clk] [siderix_bd_object get_bd_pins gqa/clk] [siderix_bd_object get_bd_pins ctl/clk]
connect_bd_net -net ddr4_ui_sync_rst [siderix_bd_object get_bd_pins ddr4_0/c0_ddr4_ui_clk_sync_rst] [siderix_bd_object get_bd_pins ddr4_rst/ext_reset_in]
connect_bd_net -net ddr4_aresetn [siderix_bd_object get_bd_pins ddr4_rst/peripheral_aresetn] [siderix_bd_object get_bd_pins ddr4_0/c0_ddr4_aresetn] [siderix_bd_object get_bd_pins ctrl_ic/aresetn] [siderix_bd_object get_bd_pins fabric/rst_n] [siderix_bd_object get_bd_pins gemv_ps/rst_n] [siderix_bd_object get_bd_pins gemv_pl/rst_n] [siderix_bd_object get_bd_pins vec_norm/rst_n] [siderix_bd_object get_bd_pins gqa/rst_n] [siderix_bd_object get_bd_pins ctl/rst_n]
connect_bd_net -net ddr4_calib_done [siderix_bd_object get_bd_pins ddr4_0/c0_init_calib_complete] [siderix_bd_object get_bd_pins fabric/ddr4_calib_done]
assign_bd_address -offset 0xA0000000 -range 0x00020000 -target_address_space [get_bd_addr_spaces ps/Data] [get_bd_addr_segs fabric/s_axi_ctrl/reg0] -force
assign_bd_address -offset 0x000500000000 -range 0x000100000000 -target_address_space [get_bd_addr_spaces ps/Data] [get_bd_addr_segs fabric/s_axi_host/reg0] -force
assign_bd_address -offset 0x00000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp0] [get_bd_addr_segs ps/SAXIGP2/HP0_DDR_LOW] -force
assign_bd_address -offset 0x000800000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp0] [get_bd_addr_segs ps/SAXIGP2/HP0_DDR_HIGH] -force
assign_bd_address -offset 0x00000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp1] [get_bd_addr_segs ps/SAXIGP0/HPC0_DDR_LOW] -force
assign_bd_address -offset 0x000800000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp1] [get_bd_addr_segs ps/SAXIGP0/HPC0_DDR_HIGH] -force
assign_bd_address -offset 0x00000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp2] [get_bd_addr_segs ps/SAXIGP4/HP2_DDR_LOW] -force
assign_bd_address -offset 0x000800000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp2] [get_bd_addr_segs ps/SAXIGP4/HP2_DDR_HIGH] -force
assign_bd_address -offset 0x00000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp3] [get_bd_addr_segs ps/SAXIGP5/HP3_DDR_LOW] -force
assign_bd_address -offset 0x000800000000 -range 0x80000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_hp3] [get_bd_addr_segs ps/SAXIGP5/HP3_DDR_HIGH] -force
assign_bd_address -offset 0x00000000 -range 0x000100000000 -target_address_space [get_bd_addr_spaces fabric/m_axi_mig] [get_bd_addr_segs ddr4_0/C0_DDR4_MEMORY_MAP/C0_DDR4_ADDRESS_BLOCK] -force
validate_bd_design
save_bd_design
