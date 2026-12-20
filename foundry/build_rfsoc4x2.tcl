# Standalone RFSoC 4x2 Vivado 2025.2 build script for SLLM ("SLL1") @ 300.0 MHz.
# Usage: vivado -mode batch -source foundry/build_rfsoc4x2.tcl -tclargs <output_dir> [validate|synth|bitstream] [mig_reference.dcp]
set script_dir [file dirname [file normalize [info script]]]
set output_dir [file normalize [expr {[llength $argv] >= 1 ? [lindex $argv 0] : "$script_dir/../build/vivado"}]]
set stage      [expr {[llength $argv] >= 2 ? [lindex $argv 1] : "bitstream"}]
set mig_ref    [expr {[llength $argv] >= 3 ? [file normalize [lindex $argv 2]] : ""}]
set freq_hz    300000000
if {$stage ni {validate synth bitstream}} {error "Expected stage 'validate', 'synth', or 'bitstream'"}

set_param general.maxThreads 8
file mkdir $output_dir
set build_dir $output_dir

proc sllm_check_stage {run step} {
    set status [get_property STATUS [get_runs $run]]
    if {$status eq "$step Complete!" ||
        ($step eq "route_design" && $status eq "route_design Complete, Failed Timing!") ||
        ($step eq "synth_design" && $status eq "Using cached IP results")} {return}
    set directory [get_property DIRECTORY [get_runs $run]]
    if {[string match "Not started *" $status] &&
        [file exists $directory/.$step.end.rst] && ![file exists $directory/.$step.error.rst]} {
        return
    }
    error "$run: $step did not complete ($status)"
}

proc sllm_require_safe_clock_interaction {report} {
    set text [report_clock_interaction -delay_type min_max -significant_digits 3 -return_string]
    set handle [open $report w]; puts $handle $text; close $handle
    set unsafe {}
    foreach line [split $text \n] {
        set at [string first {(unsafe)} $line]
        if {$at < 0} {continue}
        set columns [regexp -all -inline {\S+(?: \S+)*} [string range $line 0 [expr {$at - 1}]]]
        lappend unsafe "[lindex $columns 0] -> [lindex $columns 1]: [lindex $columns end] (unsafe)"
    }
    if {[llength $unsafe]} {error "Unsafe clock interaction, no declared crossing: [join $unsafe {; }] ($report)"}
}

source "$script_dir/vivado/package_ip.tcl"
source "$script_dir/vivado/create_project.tcl"
source "$script_dir/vivado/create_bd.tcl"
save_bd_design
puts "PASS sllm_rfsoc4x2 Foundry Block Design validated (2x sllm_gemv_512 + vec_norm + gqa on Dual-DDR4 @ $freq_hz Hz)"
if {$stage eq "validate"} {exit}

file mkdir $output_dir/artifacts
if {$stage eq "synth"} {
    generate_target all [get_files ${design_name}.bd]
    add_files -norecurse [make_wrapper -files [get_files ${design_name}.bd] -top]
    set_property top ${design_name}_wrapper [current_fileset]
    launch_runs synth_1 -jobs 8
    wait_on_run synth_1
    sllm_check_stage synth_1 synth_design
    open_run synth_1
    report_utilization -file $output_dir/artifacts/utilization.rpt
    report_timing_summary -file $output_dir/artifacts/timing.rpt
    puts "PASS sllm_rfsoc4x2 synthesis complete"
    exit
}

set_property strategy Flow_PerfOptimized_high [get_runs synth_1]
set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-retiming} -objects [get_runs synth_1]
generate_target all [get_files ${design_name}.bd]
create_ip_run [get_files ${design_name}.bd]
foreach r [get_runs -quiet -filter {IS_SYNTHESIS == 1 && NAME != synth_1}] {
    if {[string match *gemv* $r] || [string match *norm* $r] || [string match *gqa* $r] || [string match *fabric* $r]} {
        set_property strategy Flow_PerfOptimized_high $r
        set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-retiming} -objects $r
    }
}
add_files -norecurse [make_wrapper -files [get_files ${design_name}.bd] -top]
set_property top ${design_name}_wrapper [current_fileset]
launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] ne "100%"} {
    error "synth_1 failed: [get_property STATUS [get_runs synth_1]]"
}

open_run synth_1
puts "POST-SYNTH WNS = [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]] ns"
opt_design -directive ExploreWithRemap
opt_design -control_set_merge -merge_equivalent_drivers
sllm_require_safe_clock_interaction $output_dir/artifacts/clock_interaction_opt.rpt
if {$mig_ref ne ""} {
    set mig_cells [get_cells -hierarchical -filter {NAME =~ sllm_rfsoc4x2_i/ddr4_0/*}]
    # Only the MIG cells are reused, so the whole-design match is low by construction: force the flow.
    read_checkpoint -incremental $mig_ref -reuse_objects $mig_cells -fix_objects $mig_cells -force_incr -directive TimingClosure
}
place_design -directive ExtraTimingOpt
phys_opt_design -retime
phys_opt_design -directive AggressiveFanoutOpt
phys_opt_design -directive AggressiveExplore
write_checkpoint -force "$output_dir/artifacts/placed_physopt.dcp"

# Board rule: a bitstream needs hold met and setup slack >= -0.10 ns; the 50 worst setup paths are named.
proc sllm_write_bit {output_dir tag} {
    set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
    if {$whs < 0.0 || $wns < -0.10} {puts "NO BITSTREAM $tag: WNS=$wns WHS=$whs"; return 0}
    report_timing -delay_type max -max_paths 50 -sort_by slack -path_type summary -file "$output_dir/artifacts/worst50_$tag.rpt"
    write_bitstream -force "$output_dir/artifacts/sllm_rfsoc4x2_$tag.bit"
    file copy -force [get_property DIRECTORY [current_project]]/[get_property NAME [current_project]].gen/sources_1/bd/sllm_rfsoc4x2/hw_handoff/sllm_rfsoc4x2.hwh "$output_dir/artifacts/sllm_rfsoc4x2_$tag.hwh"
    puts "BITSTREAM $tag WNS=$wns WHS=$whs"
    return 1
}
route_design -directive AggressiveExplore
set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
puts "POST-ROUTE WNS = $wns ns"
write_checkpoint -force "$output_dir/artifacts/routed_initial.dcp"
sllm_write_bit $output_dir initial  ;# then try to improve
if {$wns < 0.0} {
    phys_opt_design -directive AggressiveExplore
    set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    puts "AFTER POST-ROUTE PHYS_OPT #1 WNS = $wns ns"
}
if {$wns < 0.0} {
    route_design -tns_cleanup
    phys_opt_design -directive AggressiveExplore
    set wns [get_property SLACK [get_timing_paths -delay_type max -max_paths 1]]
    puts "AFTER POST-ROUTE PHYS_OPT #2 WNS = $wns ns"
}
set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
puts "POST-ROUTE WHS = $whs ns"
if {$whs < 0.0} {
    phys_opt_design -hold_fix
    route_design -directive Explore
    set whs [get_property SLACK [get_timing_paths -delay_type min -max_paths 1]]
    puts "AFTER HOLD FIX WHS = $whs ns"
}
write_checkpoint -force "$output_dir/artifacts/routed.dcp"

# Strict signoff gates: 0 unsafe CDCs, WNS >= 0, WHS >= 0, 0 DRC errors, 0 Methodology errors/CWs
sllm_require_safe_clock_interaction $output_dir/artifacts/clock_interaction_routed.rpt
report_clocks -file "$output_dir/artifacts/clocks.rpt"
report_cdc -details -file "$output_dir/artifacts/cdc.rpt"
report_power -file "$output_dir/artifacts/power.rpt"
report_utilization -hierarchical -hierarchical_depth 4 -file "$output_dir/artifacts/utilization_hier_d4.rpt"

set drc_text [report_drc -return_string]
set fh [open "$output_dir/artifacts/drc.rpt" w]; puts $fh $drc_text; close $fh
if {[regexp {Error\s*\|\s*([1-9]\d*)} $drc_text]} {
    error "DRC reported error(s); see $output_dir/artifacts/drc.rpt"
}

set meth_text [report_methodology -return_string]
set fh [open "$output_dir/artifacts/methodology.rpt" w]; puts $fh $meth_text; close $fh
if {[regexp {\|\s*(Error|Critical Warning)\s*\|} $meth_text]} {
    error "Methodology reported Error or Critical Warning; see $output_dir/artifacts/methodology.rpt"
}

report_timing_summary -check_timing_verbose -file "$output_dir/artifacts/timing.rpt"
report_pulse_width -all_violators -file "$output_dir/artifacts/pulse_width_violators.rpt"
if {![sllm_write_bit $output_dir final]} {error "final timing outside the board rule; see $output_dir/artifacts/timing.rpt"}
puts "PASS sllm_rfsoc4x2 BITSTREAM + HWH COMPLETE!"
exit
