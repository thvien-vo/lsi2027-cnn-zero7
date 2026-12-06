# M04.3: out-of-context synthesis + placement of the whole network (cnn_core) on xc7s25.
# Usage (from the repository root, after python python/pack_weights.py):
#   vivado -mode batch -nojournal -nolog -source scripts/cnn_core_ooc.tcl [-tclargs USE_DSP]
# USE_DSP = 0 (default): conv multipliers in LUTs; 4 DSP48E1 remain (3 requant + 1 fc).
# Reports: reports/M04_ooc_cnn_core_*.rpt
set use_dsp [expr {[llength $argv] > 0 ? [lindex $argv 0] : 0}]
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep

foreach f {line_buffer window3x3 requant conv_layer maxpool2 fc_argmax cnn_core} {
    read_verilog [file join $root rtl $f.v]
}
foreach f {conv1_wp1 conv1_b conv1_m conv1_n conv2_wp2 conv2_b conv2_m conv2_n
           conv3_wp1 conv3_b conv3_m conv3_n fc_w fc_b} {
    read_mem [file join $root rtl mem $f.mem]
}

set ok 0
for {set i 1} {$i <= 3} {incr i} {
    if {![catch {synth_design -top cnn_core -part $part -mode out_of_context -generic USE_DSP=$use_dsp} msg]} {
        set ok 1
        break
    }
    puts "M04_SYNTH_RETRY $i: $msg"
}
if {!$ok} {
    puts "M04_SYNTH_FAILED cnn_core"
    exit 1
}
create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
report_utilization -file [file join $rep M04_ooc_cnn_core_synth_util.rpt]
opt_design
place_design
report_utilization -file [file join $rep M04_ooc_cnn_core_place_util.rpt]
report_timing_summary -file [file join $rep M04_ooc_cnn_core_place_timing.rpt]
puts "M04_OOC_DONE cnn_core USE_DSP=$use_dsp"
exit 0
