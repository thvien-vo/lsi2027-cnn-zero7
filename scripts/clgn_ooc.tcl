# Core OOC only: identical 100 MHz internal timing scope to archived evidence.
set root [file dirname [file dirname [file normalize [info script]]]]
set variant [lindex $argv 0]
if {$variant eq ""} {set variant b0_ep181}
if {$variant eq "b0_ep181"} {
    set core [file join $root rtl clgn clgn_core.v]
} elseif {$variant eq "kd_scratch_ep72"} {
    set core [file join $root rtl clgn variants kd_scratch_ep72 clgn_core.v]
} else {error "Expected b0_ep181 or kd_scratch_ep72"}
set rep [file join $root reports clgn ooc $variant]
file mkdir $rep
set_param general.maxThreads 4
foreach f {pad1.v window3x3.v orpool2.v} {read_verilog [list [file join $root rtl clgn $f]]}
read_verilog [list $core]
synth_design -top clgn_core -part xc7s25csga225-1 -mode out_of_context
create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
# External board/SPI timing is outside this core-only constraint set.
set_false_path -from [get_ports -filter {DIRECTION == IN && NAME != clk_sys}]
set_false_path -to [get_ports -filter {DIRECTION == OUT}]
report_utilization -file [file join $rep synth_util.rpt]
opt_design
place_design
route_design
report_route_status -file [file join $rep route_status.rpt]
report_utilization -file [file join $rep route_util.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $rep route_timing.rpt]
report_timing -delay_type max -max_paths 15 -nworst 1 -path_type full -file [file join $rep worst_paths.rpt]
report_drc -file [file join $rep drc.rpt]
write_checkpoint -force [file join $rep routed.dcp]
puts "CLGN_ROUTE_DONE $variant"
exit
