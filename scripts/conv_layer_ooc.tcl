# M03.3: out-of-context synthesis + placement of one conv layer on xc7s25; reports go to reports/
# Usage (from the repository root, after python python/pack_weights.py):
#   vivado -mode batch -nojournal -nolog -source scripts/conv_layer_ooc.tcl -tclargs <conv1|conv2|conv3> [USE_DSP]
# USE_DSP = 1 (default) puts the multipliers in DSP48E1, 0 lets Vivado choose (LUTs).
# Layer configuration (W=H, C_IN, C_OUT, CP) is the deployed one, see results/M03/M03_conv.md.
if {[llength $argv] < 1} {
    puts "Usage: -tclargs <conv1|conv2|conv3>"
    exit 1
}
set layer [lindex $argv 0]
array set cfg {
    conv1 {32 3 16 3}
    conv2 {15 16 32 2}
    conv3 {6 32 64 2}
}
if {![info exists cfg($layer)]} {
    puts "Unknown layer $layer"
    exit 1
}
lassign $cfg($layer) hw cin cout cp
set use_dsp [expr {[llength $argv] > 1 ? [lindex $argv 1] : 1}]
set tag ${layer}_dsp${use_dsp}
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep

foreach f {line_buffer window3x3 requant conv_layer} {
    read_verilog [file join $root rtl $f.v]
}
# $readmemh in conv_layer.v uses the bare file names below; read_mem makes Vivado find them
foreach f [list ${layer}_wp${cp}.mem ${layer}_b.mem ${layer}_m.mem ${layer}_n.mem] {
    read_mem [file join $root rtl mem $f]
}

# thin wrapper that fixes the parameters of this layer
set wrap [file join $rep conv_ooc_${tag}.v]
set fh [open $wrap w]
puts $fh "module conv_ooc_top ("
puts $fh "    input  wire clk_sys, input wire rst,"
puts $fh "    input  wire in_valid, output wire in_ready, input wire \[[expr {$cin * 8 - 1}]:0\] in_data,"
puts $fh "    output wire out_valid, input wire out_ready, output wire \[[expr {$cout * 8 - 1}]:0\] out_data);"
puts $fh "    conv_layer #(.W($hw), .H($hw), .C_IN($cin), .C_OUT($cout), .CP($cp), .USE_DSP($use_dsp),"
puts $fh "        .WFILE(\"${layer}_wp${cp}.mem\"), .BFILE(\"${layer}_b.mem\"),"
puts $fh "        .MFILE(\"${layer}_m.mem\"), .NFILE(\"${layer}_n.mem\")) u_conv ("
puts $fh "        .clk_sys(clk_sys), .rst(rst), .in_valid(in_valid), .in_ready(in_ready), .in_data(in_data),"
puts $fh "        .out_valid(out_valid), .out_ready(out_ready), .out_data(out_data));"
puts $fh "endmodule"
close $fh
read_verilog $wrap

# Vivado 2022.2 on Windows sometimes fails at random while reading its own internal files; retry
set ok 0
for {set i 1} {$i <= 3} {incr i} {
    if {![catch {synth_design -top conv_ooc_top -part $part -mode out_of_context} msg]} {
        set ok 1
        break
    }
    puts "M03_SYNTH_RETRY $i: $msg"
}
if {!$ok} {
    puts "M03_SYNTH_FAILED $layer"
    exit 1
}
create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
report_utilization -file [file join $rep M03_ooc_${tag}_synth_util.rpt]
opt_design
place_design
report_utilization -file [file join $rep M03_ooc_${tag}_place_util.rpt]
report_timing_summary -file [file join $rep M03_ooc_${tag}_place_timing.rpt]
puts "M03_OOC_DONE $tag"
exit 0
