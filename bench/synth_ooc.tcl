# Vivado 2025.2 Out-of-Context Synthesis + Place-and-Route on AMD RFSoC 4x2 (xczu48dr-ffvg1517-2-e)
# Strictly <= 8 threads per session.
# argv: rtl_path clock_ns out_dir [ip_name]
set rtl_path [file normalize [lindex $argv 0]]
set clock_ns [lindex $argv 1]
set out_dir  [file normalize [lindex $argv 2]]
set ip_name  [expr {[llength $argv] >= 4 ? [lindex $argv 3] : "siderix_kernel"}]
set top_name [expr {[llength $argv] >= 5 ? [lindex $argv 4] : "siderix_kernel"}]

set_param general.maxThreads 8
file delete -force $out_dir
file mkdir $out_dir

create_project -in_memory -part xczu48dr-ffvg1517-2-e
if {[file isdirectory $rtl_path]} {
    set files [lsort [glob -nocomplain "$rtl_path/*.v" "$rtl_path/*.sv"]]
    read_verilog -sv $files
} else {
    read_verilog -sv $rtl_path
}

set xdc_file "$out_dir/ooc.xdc"
set fp [open $xdc_file w]
puts $fp "create_clock -name clk -period $clock_ns \[get_ports clk\]"
close $fp
read_xdc -mode out_of_context $xdc_file

synth_design -top $top_name -part xczu48dr-ffvg1517-2-e -mode out_of_context -retiming
opt_design -directive ExploreWithRemap
place_design -directive ExtraTimingOpt
phys_opt_design -retime
route_design -directive AggressiveExplore
set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
if {$wns < 0.0} {
    phys_opt_design -directive AggressiveExplore
    route_design -tns_cleanup
    set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
}
report_utilization -file "$out_dir/utilization.rpt"
report_utilization -hierarchical -hierarchical_depth 3 -file "$out_dir/utilization_hier.rpt"
report_timing_summary -file "$out_dir/timing.rpt"
report_power -file "$out_dir/power.rpt"
write_checkpoint -force "$out_dir/routed.dcp"
set fmax [expr {1000.0 / ($clock_ns - $wns)}]
puts "OOC_RESULT name=$ip_name target_ns=$clock_ns wns_ns=$wns whs_ns=$whs fmax_mhz=[format %.2f $fmax]"
exit
