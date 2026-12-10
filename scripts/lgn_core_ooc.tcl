# L02: out-of-context synthesis + placement of the logic gate network core (lgn_core) on xc7s25.
# Usage (from the repository root, after python python/l02_gen_rtl.py):
#   vivado -mode batch -nojournal -nolog -source scripts/lgn_core_ooc.tcl
# Reports: reports/L02_ooc_lgn_core_*.rpt
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep

read_verilog [file join $root rtl line_buffer.v]
read_verilog [file join $root rtl window3x3.v]
read_verilog [file join $root rtl l02 orpool2.v]
read_verilog [file join $root rtl l02 pad1.v]
read_verilog [file join $root rtl l02 lgn_core.v]

set ok 0
for {set i 1} {$i <= 3} {incr i} {
    if {![catch {synth_design -top lgn_core -part $part -mode out_of_context} msg]} {
        set ok 1
        break
    }
    puts "L02_SYNTH_RETRY $i: $msg"
}
if {!$ok} {
    puts "L02_SYNTH_FAILED lgn_core"
    exit 1
}
create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
report_utilization -file [file join $rep L02_ooc_lgn_core_synth_util.rpt]
opt_design
place_design
report_utilization -file [file join $rep L02_ooc_lgn_core_place_util.rpt]
report_timing_summary -file [file join $rep L02_ooc_lgn_core_place_timing.rpt]
puts "L02_OOC_DONE lgn_core"
exit 0
