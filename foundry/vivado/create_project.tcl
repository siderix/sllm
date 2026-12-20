# Vivado 2025.2 project creation script for SLLM on AMD RFSoC 4x2 (xczu48dr-ffvg1517-2-e).
set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize "$script_dir/../.."]
if {![info exists build_dir]} { set build_dir [file normalize "$repo_root/build/vivado"] }
set project_name rfsoc4x2_sllm
set project_dir  [file normalize "$build_dir/vivado_project/$project_name"]
if {[file exists $project_dir]} { file delete -force $project_dir }
create_project $project_name $project_dir -part xczu48dr-ffvg1517-2-e -force
set_property BOARD_PART realdigital.org:rfsoc4x2:part0:1.0 [current_project]
set_property target_language Verilog [current_project]
set_property XPM_LIBRARIES {XPM_CDC XPM_FIFO XPM_MEMORY} [current_project]
set_property ip_repo_paths [list "$build_dir/ip_repo"] [current_project]
update_ip_catalog
add_files -fileset constrs_1 -norecurse [file normalize "$repo_root/foundry/rfsoc4x2_pl_ddr4.xdc"]
add_files -norecurse [file normalize "$repo_root/rtl/sllm_fabric.v"]
update_compile_order -fileset sources_1
