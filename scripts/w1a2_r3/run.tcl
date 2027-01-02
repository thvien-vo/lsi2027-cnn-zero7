# Full-chip implementation of top_zero7_w1a2r3. Run from a directory that holds all sources.
# argv: verilog defines (W1A2_CLK120 for the 120 MHz build)
set_param general.maxThreads 8
read_verilog [glob *.v]
read_xdc zero7_w1a2.xdc
if {$argc} { synth_design -top top_zero7_w1a2r3 -part xc7s25csga225-1 -verilog_define $argv
} else { synth_design -top top_zero7_w1a2r3 -part xc7s25csga225-1 }
report_utilization -file synth.rpt
opt_design
place_design
phys_opt_design -directive ExploreWithHoldFix
route_design
report_route_status -file route.rpt
report_utilization -file util.rpt
report_utilization -hierarchical -file hierarchy.rpt
report_clocks -file clocks.rpt
report_timing_summary -delay_type min_max -report_unconstrained -check_timing_verbose -max_paths 10 -file timing.rpt
report_timing -max_paths 20 -nworst 1 -file setup_paths.rpt
report_drc -file drc.rpt
report_methodology -file methodology.rpt
report_cdc -details -file cdc.rpt
report_power -file power_vectorless.rpt
write_checkpoint -force routed.dcp
set wns [get_property SLACK [get_timing_paths -setup]]
set whs [get_property SLACK [get_timing_paths -hold]]
set f [open summary.txt w]
puts $f "WNS $wns ns, WHS $whs ns"
foreach {n pat} {LUT {Slice LUTs}  FF {Slice Registers} BRAM {Block RAM Tile} DSP {DSPs}} {
  foreach l [split [report_utilization -return_string] "\n"] { if {[string match "| $pat*" $l]} { puts $f "$n $l"; break } }
}
# Fail the batch command before bit generation on missing, invalid or negative slack.
proc passes_slack {value} {
  return [expr {[string is double -strict $value] && $value >= 0.0 && $value < Inf}]
}
set passed [expr {[passes_slack $wns] && [passes_slack $whs]}]
puts $f [expr {$passed ? "TIMING_MET" : "TIMING_FAILED"}]
close $f
set f [open summary.txt r]
puts [read $f]
close $f
if {!$passed} { exit 1 }
write_bitstream -force top_zero7_w1a2r3.bit
