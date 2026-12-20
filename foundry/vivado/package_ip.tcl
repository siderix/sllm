# Vivado 2025.2 IP packaging script for SLLM RTL cores (standalone; no Siderix CLI required).
set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
if {![info exists build_dir]} { set build_dir [file normalize "$repo_root/build/vivado"] }
set foundry_root $build_dir
set ip_root [file normalize "$foundry_root/ip_repo/sllm_ctl"]
if {[file exists $ip_root]} { file delete -force $ip_root }
set ip_proj [file join $foundry_root ip_packager_project sllm_ctl]
if {[file exists $ip_proj]} { file delete -force $ip_proj }
create_project package_sllm_ctl $ip_proj -part xczu48dr-ffvg1517-2-e -force
set_property target_language Verilog [current_project]
set ooc_xdc "$ip_proj/kernel_ooc.xdc"
set fd [open $ooc_xdc w]
puts $fd {create_clock -name clk -period 2.500000000 [get_ports clk]}
close $fd
add_files -fileset constrs_1 -norecurse $ooc_xdc
set_property USED_IN {synthesis implementation out_of_context} [get_files $ooc_xdc]
set kernel_rtl [file join $repo_root rtl sllm_ctl.v]
add_files -norecurse $kernel_rtl
set_property file_type SystemVerilog [get_files $kernel_rtl]
set_property top sllm_ctl [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $ip_root -vendor siderix.io -library siderix -taxonomy /Siderix -import_files -force
set core [ipx::current_core]
set_property name sllm_ctl $core
set_property version 1.0 $core
set_property display_name {Siderix sllm_ctl} $core
proc siderix_add_port_map {bus logical physical} {
  set map [ipx::add_port_map $logical $bus]
  set_property physical_name $physical $map
}
proc siderix_add_bus_parameter {bus name value} {
  set param [ipx::add_bus_parameter $name $bus]
  set_property value $value $param
}
set clk_bus [ipx::add_bus_interface clk $core]
set_property abstraction_type_vlnv xilinx.com:signal:clock_rtl:1.0 $clk_bus
set_property bus_type_vlnv xilinx.com:signal:clock:1.0 $clk_bus
set_property interface_mode slave $clk_bus
siderix_add_port_map $clk_bus CLK clk
siderix_add_bus_parameter $clk_bus FREQ_HZ 300000000
siderix_add_bus_parameter $clk_bus ASSOCIATED_BUSIF {m_axis_gqa_cmd:m_axis_ra_cmd:m_axis_kv_cmd:m_axis_kv:m_axis_kv_scale:m_axis_app_cmd:m_axis_app:m_axis_uram_w:m_axis_done:s_axis_desc:s_axis_kv:s_axis_app:s_axis_app_scale:s_axis_out:s_axis_res}
siderix_add_bus_parameter $clk_bus ASSOCIATED_RESET rst_n
set rst_bus [ipx::add_bus_interface rst_n $core]
set_property abstraction_type_vlnv xilinx.com:signal:reset_rtl:1.0 $rst_bus
set_property bus_type_vlnv xilinx.com:signal:reset:1.0 $rst_bus
set_property interface_mode slave $rst_bus
siderix_add_port_map $rst_bus RST rst_n
siderix_add_bus_parameter $rst_bus POLARITY ACTIVE_LOW
set axis_bus [ipx::add_bus_interface m_axis_gqa_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_gqa_cmd_tdata
siderix_add_port_map $axis_bus TVALID m_axis_gqa_cmd_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_gqa_cmd_tready
set axis_bus [ipx::add_bus_interface m_axis_ra_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_ra_cmd_tdata
siderix_add_port_map $axis_bus TVALID m_axis_ra_cmd_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_ra_cmd_tready
set axis_bus [ipx::add_bus_interface m_axis_kv_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_kv_cmd_tdata
siderix_add_port_map $axis_bus TVALID m_axis_kv_cmd_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_kv_cmd_tready
set axis_bus [ipx::add_bus_interface m_axis_kv $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_kv_tdata
siderix_add_port_map $axis_bus TVALID m_axis_kv_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_kv_tready
set axis_bus [ipx::add_bus_interface m_axis_kv_scale $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 4
siderix_add_port_map $axis_bus TDATA m_axis_kv_scale_tdata
siderix_add_port_map $axis_bus TVALID m_axis_kv_scale_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_kv_scale_tready
set axis_bus [ipx::add_bus_interface m_axis_app_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_app_cmd_tdata
siderix_add_port_map $axis_bus TVALID m_axis_app_cmd_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_app_cmd_tready
set axis_bus [ipx::add_bus_interface m_axis_app $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 64
siderix_add_port_map $axis_bus TDATA m_axis_app_tdata
siderix_add_port_map $axis_bus TVALID m_axis_app_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_app_tready
set axis_bus [ipx::add_bus_interface m_axis_uram_w $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 12
siderix_add_port_map $axis_bus TDATA m_axis_uram_w_tdata
siderix_add_port_map $axis_bus TVALID m_axis_uram_w_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_uram_w_tready
set axis_bus [ipx::add_bus_interface m_axis_done $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 4
siderix_add_port_map $axis_bus TDATA m_axis_done_tdata
siderix_add_port_map $axis_bus TVALID m_axis_done_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_done_tready
set axis_bus [ipx::add_bus_interface s_axis_desc $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 32
siderix_add_port_map $axis_bus TDATA s_axis_desc_tdata
siderix_add_port_map $axis_bus TVALID s_axis_desc_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_desc_tready
set axis_bus [ipx::add_bus_interface s_axis_kv $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 64
siderix_add_port_map $axis_bus TDATA s_axis_kv_tdata
siderix_add_port_map $axis_bus TVALID s_axis_kv_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_kv_tready
set axis_bus [ipx::add_bus_interface s_axis_app $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_app_tdata
siderix_add_port_map $axis_bus TVALID s_axis_app_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_app_tready
siderix_add_port_map $axis_bus TLAST s_axis_app_tlast
set axis_bus [ipx::add_bus_interface s_axis_app_scale $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 4
siderix_add_port_map $axis_bus TDATA s_axis_app_scale_tdata
siderix_add_port_map $axis_bus TVALID s_axis_app_scale_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_app_scale_tready
set axis_bus [ipx::add_bus_interface s_axis_out $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_out_tdata
siderix_add_port_map $axis_bus TVALID s_axis_out_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_out_tready
siderix_add_port_map $axis_bus TLAST s_axis_out_tlast
set axis_bus [ipx::add_bus_interface s_axis_res $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 12
siderix_add_port_map $axis_bus TDATA s_axis_res_tdata
siderix_add_port_map $axis_bus TVALID s_axis_res_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_res_tready
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
close_project
puts "Siderix IP packaged: $ip_root/component.xml"
# Vivado 2025.2 IP packaging script for SLLM RTL cores (standalone; no Siderix CLI required).
set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
if {![info exists build_dir]} { set build_dir [file normalize "$repo_root/build/vivado"] }
set foundry_root $build_dir
set ip_root [file normalize "$foundry_root/ip_repo/sllm_gemv_512"]
if {[file exists $ip_root]} { file delete -force $ip_root }
set ip_proj [file join $foundry_root ip_packager_project sllm_gemv_512]
if {[file exists $ip_proj]} { file delete -force $ip_proj }
create_project package_sllm_gemv_512 $ip_proj -part xczu48dr-ffvg1517-2-e -force
set_property target_language Verilog [current_project]
set ooc_xdc "$ip_proj/kernel_ooc.xdc"
set fd [open $ooc_xdc w]
puts $fd {create_clock -name clk -period 2.500000000 [get_ports clk]}
close $fd
add_files -fileset constrs_1 -norecurse $ooc_xdc
set_property USED_IN {synthesis implementation out_of_context} [get_files $ooc_xdc]
set kernel_rtl [file join $repo_root rtl sllm_gemv_512.v]
add_files -norecurse $kernel_rtl
set_property file_type SystemVerilog [get_files $kernel_rtl]
set_property top sllm_gemv_512 [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $ip_root -vendor siderix.io -library siderix -taxonomy /Siderix -import_files -force
set core [ipx::current_core]
set_property name sllm_gemv_512 $core
set_property version 1.0 $core
set_property display_name {Siderix sllm_gemv_512} $core
proc siderix_add_port_map {bus logical physical} {
  set map [ipx::add_port_map $logical $bus]
  set_property physical_name $physical $map
}
proc siderix_add_bus_parameter {bus name value} {
  set param [ipx::add_bus_parameter $name $bus]
  set_property value $value $param
}
set clk_bus [ipx::add_bus_interface clk $core]
set_property abstraction_type_vlnv xilinx.com:signal:clock_rtl:1.0 $clk_bus
set_property bus_type_vlnv xilinx.com:signal:clock:1.0 $clk_bus
set_property interface_mode slave $clk_bus
siderix_add_port_map $clk_bus CLK clk
siderix_add_bus_parameter $clk_bus FREQ_HZ 300000000
siderix_add_bus_parameter $clk_bus ASSOCIATED_BUSIF {m_axis_out:s_axis_cmd:s_axis_act:s_axis_w_lo:s_axis_w_hi:s_axis_scale}
siderix_add_bus_parameter $clk_bus ASSOCIATED_RESET rst_n
set rst_bus [ipx::add_bus_interface rst_n $core]
set_property abstraction_type_vlnv xilinx.com:signal:reset_rtl:1.0 $rst_bus
set_property bus_type_vlnv xilinx.com:signal:reset:1.0 $rst_bus
set_property interface_mode slave $rst_bus
siderix_add_port_map $rst_bus RST rst_n
siderix_add_bus_parameter $rst_bus POLARITY ACTIVE_LOW
set axis_bus [ipx::add_bus_interface m_axis_out $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_out_tdata
siderix_add_port_map $axis_bus TVALID m_axis_out_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_out_tready
siderix_add_port_map $axis_bus TLAST m_axis_out_tlast
set axis_bus [ipx::add_bus_interface s_axis_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_cmd_tdata
siderix_add_port_map $axis_bus TVALID s_axis_cmd_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_cmd_tready
set axis_bus [ipx::add_bus_interface s_axis_act $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_act_tdata
siderix_add_port_map $axis_bus TVALID s_axis_act_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_act_tready
set axis_bus [ipx::add_bus_interface s_axis_w_lo $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 32
siderix_add_port_map $axis_bus TDATA s_axis_w_lo_tdata
siderix_add_port_map $axis_bus TVALID s_axis_w_lo_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_w_lo_tready
set axis_bus [ipx::add_bus_interface s_axis_w_hi $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 32
siderix_add_port_map $axis_bus TDATA s_axis_w_hi_tdata
siderix_add_port_map $axis_bus TVALID s_axis_w_hi_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_w_hi_tready
set axis_bus [ipx::add_bus_interface s_axis_scale $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_scale_tdata
siderix_add_port_map $axis_bus TVALID s_axis_scale_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_scale_tready
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
close_project
puts "Siderix IP packaged: $ip_root/component.xml"
# Vivado 2025.2 IP packaging script for SLLM RTL cores (standalone; no Siderix CLI required).
set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
if {![info exists build_dir]} { set build_dir [file normalize "$repo_root/build/vivado"] }
set foundry_root $build_dir
set ip_root [file normalize "$foundry_root/ip_repo/sllm_gqa_rope"]
if {[file exists $ip_root]} { file delete -force $ip_root }
set ip_proj [file join $foundry_root ip_packager_project sllm_gqa_rope]
if {[file exists $ip_proj]} { file delete -force $ip_proj }
create_project package_sllm_gqa_rope $ip_proj -part xczu48dr-ffvg1517-2-e -force
set_property target_language Verilog [current_project]
set ooc_xdc "$ip_proj/kernel_ooc.xdc"
set fd [open $ooc_xdc w]
puts $fd {create_clock -name clk -period 2.500000000 [get_ports clk]}
close $fd
add_files -fileset constrs_1 -norecurse $ooc_xdc
set_property USED_IN {synthesis implementation out_of_context} [get_files $ooc_xdc]
set kernel_rtl [file join $repo_root rtl sllm_gqa_rope.v]
add_files -norecurse $kernel_rtl
set_property file_type SystemVerilog [get_files $kernel_rtl]
set_property top sllm_gqa_rope [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $ip_root -vendor siderix.io -library siderix -taxonomy /Siderix -import_files -force
set core [ipx::current_core]
set_property name sllm_gqa_rope $core
set_property version 1.0 $core
set_property display_name {Siderix sllm_gqa_rope} $core
proc siderix_add_port_map {bus logical physical} {
  set map [ipx::add_port_map $logical $bus]
  set_property physical_name $physical $map
}
proc siderix_add_bus_parameter {bus name value} {
  set param [ipx::add_bus_parameter $name $bus]
  set_property value $value $param
}
set clk_bus [ipx::add_bus_interface clk $core]
set_property abstraction_type_vlnv xilinx.com:signal:clock_rtl:1.0 $clk_bus
set_property bus_type_vlnv xilinx.com:signal:clock:1.0 $clk_bus
set_property interface_mode slave $clk_bus
siderix_add_port_map $clk_bus CLK clk
siderix_add_bus_parameter $clk_bus FREQ_HZ 300000000
siderix_add_bus_parameter $clk_bus ASSOCIATED_BUSIF {m_axis_kv_append:m_axis_kv_append_scale:m_axis_out:s_axis_cmd:s_axis_qkv:s_axis_kv:s_axis_kv_scale}
siderix_add_bus_parameter $clk_bus ASSOCIATED_RESET rst_n
set rst_bus [ipx::add_bus_interface rst_n $core]
set_property abstraction_type_vlnv xilinx.com:signal:reset_rtl:1.0 $rst_bus
set_property bus_type_vlnv xilinx.com:signal:reset:1.0 $rst_bus
set_property interface_mode slave $rst_bus
siderix_add_port_map $rst_bus RST rst_n
siderix_add_bus_parameter $rst_bus POLARITY ACTIVE_LOW
set axis_bus [ipx::add_bus_interface m_axis_kv_append $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_kv_append_tdata
siderix_add_port_map $axis_bus TVALID m_axis_kv_append_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_kv_append_tready
siderix_add_port_map $axis_bus TLAST m_axis_kv_append_tlast
set axis_bus [ipx::add_bus_interface m_axis_kv_append_scale $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 4
siderix_add_port_map $axis_bus TDATA m_axis_kv_append_scale_tdata
siderix_add_port_map $axis_bus TVALID m_axis_kv_append_scale_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_kv_append_scale_tready
set axis_bus [ipx::add_bus_interface m_axis_out $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_out_tdata
siderix_add_port_map $axis_bus TVALID m_axis_out_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_out_tready
siderix_add_port_map $axis_bus TLAST m_axis_out_tlast
set axis_bus [ipx::add_bus_interface s_axis_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_cmd_tdata
siderix_add_port_map $axis_bus TVALID s_axis_cmd_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_cmd_tready
set axis_bus [ipx::add_bus_interface s_axis_qkv $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_qkv_tdata
siderix_add_port_map $axis_bus TVALID s_axis_qkv_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_qkv_tready
set axis_bus [ipx::add_bus_interface s_axis_kv $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_kv_tdata
siderix_add_port_map $axis_bus TVALID s_axis_kv_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_kv_tready
set axis_bus [ipx::add_bus_interface s_axis_kv_scale $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 4
siderix_add_port_map $axis_bus TDATA s_axis_kv_scale_tdata
siderix_add_port_map $axis_bus TVALID s_axis_kv_scale_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_kv_scale_tready
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
close_project
puts "Siderix IP packaged: $ip_root/component.xml"
# Vivado 2025.2 IP packaging script for SLLM RTL cores (standalone; no Siderix CLI required).
set script_dir [file dirname [file normalize [info script]]]
set repo_root [file normalize "$script_dir/../.."]
if {![info exists build_dir]} { set build_dir [file normalize "$repo_root/build/vivado"] }
set foundry_root $build_dir
set ip_root [file normalize "$foundry_root/ip_repo/sllm_vec_norm"]
if {[file exists $ip_root]} { file delete -force $ip_root }
set ip_proj [file join $foundry_root ip_packager_project sllm_vec_norm]
if {[file exists $ip_proj]} { file delete -force $ip_proj }
create_project package_sllm_vec_norm $ip_proj -part xczu48dr-ffvg1517-2-e -force
set_property target_language Verilog [current_project]
set ooc_xdc "$ip_proj/kernel_ooc.xdc"
set fd [open $ooc_xdc w]
puts $fd {create_clock -name clk -period 2.500000000 [get_ports clk]}
close $fd
add_files -fileset constrs_1 -norecurse $ooc_xdc
set_property USED_IN {synthesis implementation out_of_context} [get_files $ooc_xdc]
set kernel_rtl [file join $repo_root rtl sllm_vec_norm.v]
add_files -norecurse $kernel_rtl
set_property file_type SystemVerilog [get_files $kernel_rtl]
set_property top sllm_vec_norm [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $ip_root -vendor siderix.io -library siderix -taxonomy /Siderix -import_files -force
set core [ipx::current_core]
set_property name sllm_vec_norm $core
set_property version 1.0 $core
set_property display_name {Siderix sllm_vec_norm} $core
proc siderix_add_port_map {bus logical physical} {
  set map [ipx::add_port_map $logical $bus]
  set_property physical_name $physical $map
}
proc siderix_add_bus_parameter {bus name value} {
  set param [ipx::add_bus_parameter $name $bus]
  set_property value $value $param
}
set clk_bus [ipx::add_bus_interface clk $core]
set_property abstraction_type_vlnv xilinx.com:signal:clock_rtl:1.0 $clk_bus
set_property bus_type_vlnv xilinx.com:signal:clock:1.0 $clk_bus
set_property interface_mode slave $clk_bus
siderix_add_port_map $clk_bus CLK clk
siderix_add_bus_parameter $clk_bus FREQ_HZ 300000000
siderix_add_bus_parameter $clk_bus ASSOCIATED_BUSIF {m_axis_out:s_axis_cmd:s_axis_a:s_axis_b}
siderix_add_bus_parameter $clk_bus ASSOCIATED_RESET rst_n
set rst_bus [ipx::add_bus_interface rst_n $core]
set_property abstraction_type_vlnv xilinx.com:signal:reset_rtl:1.0 $rst_bus
set_property bus_type_vlnv xilinx.com:signal:reset:1.0 $rst_bus
set_property interface_mode slave $rst_bus
siderix_add_port_map $rst_bus RST rst_n
siderix_add_bus_parameter $rst_bus POLARITY ACTIVE_LOW
set axis_bus [ipx::add_bus_interface m_axis_out $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode master $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA m_axis_out_tdata
siderix_add_port_map $axis_bus TVALID m_axis_out_tvalid
siderix_add_port_map $axis_bus TREADY m_axis_out_tready
siderix_add_port_map $axis_bus TLAST m_axis_out_tlast
set axis_bus [ipx::add_bus_interface s_axis_cmd $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_cmd_tdata
siderix_add_port_map $axis_bus TVALID s_axis_cmd_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_cmd_tready
set axis_bus [ipx::add_bus_interface s_axis_a $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_a_tdata
siderix_add_port_map $axis_bus TVALID s_axis_a_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_a_tready
set axis_bus [ipx::add_bus_interface s_axis_b $core]
set_property abstraction_type_vlnv xilinx.com:interface:axis_rtl:1.0 $axis_bus
set_property bus_type_vlnv xilinx.com:interface:axis:1.0 $axis_bus
set_property interface_mode slave $axis_bus
siderix_add_bus_parameter $axis_bus TDATA_NUM_BYTES 8
siderix_add_port_map $axis_bus TDATA s_axis_b_tdata
siderix_add_port_map $axis_bus TVALID s_axis_b_tvalid
siderix_add_port_map $axis_bus TREADY s_axis_b_tready
ipx::update_checksums $core
ipx::check_integrity $core
ipx::save_core $core
close_project
puts "Siderix IP packaged: $ip_root/component.xml"
