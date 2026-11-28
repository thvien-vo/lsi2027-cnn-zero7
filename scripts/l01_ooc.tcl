# L01 step 5: out-of-context synthesis + placement of one module on xc7s25; reports go to reports/
# Usage: vivado -mode batch -nojournal -nolog -source scripts/l01_ooc.tcl -tclargs <top> <file.v>
if {[llength $argv] < 2} {
    puts "Usage: -tclargs <top> <file.v>"
    exit 1
}
set top  [lindex $argv 0]
set src  [lindex $argv 1]
set part xc7s25csga225-1
set rep  reports

file mkdir $rep
read_verilog $src
# Vivado 2022.2 on Windows sometimes fails at random while reading its own internal
# files ("couldn't read file .../scripts/rt/..."); retry up to 3 times.
set ok 0
for {set i 1} {$i <= 3} {incr i} {
    if {![catch {synth_design -top $top -part $part -mode out_of_context} msg]} {
        set ok 1
        break
    }
    puts "L01_SYNTH_RETRY $i: $msg"
}
if {!$ok} {
    puts "L01_SYNTH_FAILED $top"
    exit 1
}
create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
report_utilization -file $rep/L01_ooc_${top}_synth_util.rpt
opt_design
place_design
report_utilization -file $rep/L01_ooc_${top}_place_util.rpt
report_timing_summary -file $rep/L01_ooc_${top}_place_timing.rpt
puts "L01_OOC_DONE $top"
exit 0
