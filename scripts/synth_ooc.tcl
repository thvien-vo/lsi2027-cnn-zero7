# M03 step 6: out-of-context synthesis, placement and routing of one conv3x3 configuration
# on xc7s25csga225-1 with a 100 MHz clk_sys. Reports go to reports/M03_ooc_<layer>_p<P>_*.rpt.
# Usage (from the repository root):
#   vivado -mode batch -nojournal -nolog -source scripts/synth_ooc.tcl -tclargs <conv1|conv2|conv3> <P>
# The packed weight file rtl/mem/<layer>_w_p<P>.mem must exist (python/pack_weights.py).
if {[llength $argv] < 2} {
    puts "Usage: -tclargs <conv1|conv2|conv3> <P>"
    exit 1
}
set layer [lindex $argv 0]
set p     [lindex $argv 1]
# layer: W (= H), C_IN, C_OUT
array set cfg {
    conv1 {32 3 16}
    conv2 {15 16 32}
    conv3 {6 32 64}
}
if {![info exists cfg($layer)]} {
    puts "Unknown layer $layer"
    exit 1
}
lassign $cfg($layer) hw cin cout
if {$cout % $p != 0} {
    puts "P = $p does not divide C_OUT = $cout"
    exit 1
}
set tag  ${layer}_p${p}
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep

foreach f {line_buffer window3x3 mac_array requant conv3x3} {
    read_verilog [file join $root rtl $f.v]
}
# $readmemh uses the bare file names below; read_mem lets Vivado find them
set mems [list ${layer}_w_p${p}.mem ${layer}_b.mem ${layer}_m.mem ${layer}_n.mem]
foreach f $mems {
    read_mem [file join $root rtl mem $f]
}

# thin wrapper that fixes the parameters of this configuration (string parameters included)
set wrap [file join $rep M03_ooc_${tag}_top.v]
set fh [open $wrap w]
puts $fh "module conv_ooc_top ("
puts $fh "    input  wire clk_sys, input wire rst,"
puts $fh "    input  wire in_valid, output wire in_ready, input wire \[[expr {$cin * 8 - 1}]:0\] in_data,"
puts $fh "    output wire out_valid, input wire out_ready, output wire \[7:0\] out_data);"
puts $fh "    conv3x3 #(.W($hw), .H($hw), .C_IN($cin), .C_OUT($cout), .P($p),"
puts $fh "        .W_FILE(\"[lindex $mems 0]\"), .B_FILE(\"[lindex $mems 1]\"),"
puts $fh "        .M_FILE(\"[lindex $mems 2]\"), .N_FILE(\"[lindex $mems 3]\")) u_conv ("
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
    puts "M03_SYNTH_FAILED $tag"
    exit 1
}
create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
report_utilization -file [file join $rep M03_ooc_${tag}_synth_util.rpt]
opt_design
place_design
report_utilization -file [file join $rep M03_ooc_${tag}_place_util.rpt]
route_design
report_utilization -file [file join $rep M03_ooc_${tag}_route_util.rpt]
report_timing_summary -file [file join $rep M03_ooc_${tag}_route_timing.rpt]
set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
puts "M03_OOC_DONE $tag WNS=$wns"
exit 0
