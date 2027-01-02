# Full-chip implementation of top_zero7_w1a2. Run from a directory that holds all sources.
set_param general.maxThreads 6
read_verilog [glob *.v]
read_xdc zero7_w1a2.xdc
# argv: verilog defines, W1A2_CLK120 for the 120 MHz build
if {$argc} { synth_design -top top_zero7_w1a2 -part xc7s25csga225-1 -verilog_define $argv
} else { synth_design -top top_zero7_w1a2 -part xc7s25csga225-1 }
report_utilization -file synth.rpt
write_checkpoint -force synth.dcp
opt_design
place_design
phys_opt_design -directive ExploreWithHoldFix
route_design
report_route_status -file route.rpt
report_utilization -file util.rpt
report_utilization -hierarchical -file hierarchy.rpt
report_clocks -file clocks.rpt
report_clock_interaction -file clock_interaction.rpt
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -max_paths 10 -file timing.rpt
report_timing -max_paths 20 -nworst 1 -file setup_paths.rpt
report_timing -delay_type min -max_paths 10 -file hold_paths.rpt
report_drc -file drc.rpt
report_methodology -file methodology.rpt
report_cdc -details -file cdc.rpt
report_power -file power_vectorless.rpt
write_checkpoint -force routed.dcp
set wns [get_property SLACK [get_timing_paths -setup]]
set whs [get_property SLACK [get_timing_paths -hold]]
proc slack_ok {value} {
    return [expr {[string is double -strict $value] && $value >= 0.0 && $value < Inf}]
}
set met [expr {[slack_ok $wns] && [slack_ok $whs]}]
set fd [open summary.txt w]
puts $fd "WNS $wns ns, WHS $whs ns"
puts $fd [expr {$met ? "TIMING_MET" : "TIMING_FAILED"}]
close $fd
if {!$met} { exit 1 }
write_bitstream -force top_zero7_w1a2.bit
