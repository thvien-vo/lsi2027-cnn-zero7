# M05 step 2: build the bitstream of top_zero7 for the ZERO7 board (xc7s25csga225-1).
# Non-project flow: synth, opt, place, route, reports, checks, bitstream.
# Usage (from a work folder outside the repository, e.g. ~/vivado_proj/m05_top):
#   vivado -mode batch -nojournal -log build_top.log -source <repo>/scripts/build_top.tcl
# Everything is written to the current folder:
#   top_zero7.bit, top_zero7_routed.dcp   (the copies of an earlier run are deleted first)
#   reports/M05_top_*.rpt, reports/M05_top_checks.txt
# Exit code 1 and no bitstream if a step fails, a port does not match the pin table, a net is
# unrouted, a latch exists, or WNS or WHS is negative. The clock frequency is never changed here.
# Last line on success: M05_DONE top WNS=<ns> WHS=<ns> BIT=<path>
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set work [file normalize [pwd]]
if {[string first "$root/" "$work/"] == 0} {
    puts "M05_FAIL run this script from a work folder outside the repository, not from $work"
    exit 1
}
set rep [file join $work reports]
set bit [file join $work top_zero7.bit]
set dcp [file join $work top_zero7_routed.dcp]
file mkdir $rep
# an old bitstream must not survive a failed build
file delete -force $bit $dcp
set chk [open [file join $rep M05_top_checks.txt] w]

proc note {msg} {
    puts $::chk $msg
    flush $::chk
    puts "M05_CHECK $msg"
}

proc fail {reasons} {
    foreach r $reasons { note "FAIL: $r" }
    note "no bitstream written"
    close $::chk
    puts "M05_FAILED top"
    exit 1
}

proc rpt {name} { return [file join $::rep M05_top_$name.rpt] }

proc read_text {path} {
    set fh [open $path r]
    set txt [read $fh]
    close $fh
    return $txt
}

# "Used" column of one row of report_utilization; "N/A" if the row is not found
proc util_used {txt row} {
    if {[regexp -line "^\\|\\s*${row}\\*?\\s*\\|\\s*(\[0-9.\]+)\\s*\\|" $txt -> used]} { return $used }
    return "N/A"
}

proc critical_count {} { return [get_msg_config -count -severity {CRITICAL WARNING}] }

# ---------------------------------------------------------------- sources
# same RTL and .mem lists as mode "top" of synth_m04.tcl
set files {line_buffer window3x3 mac_array requant conv3x3 chan_gather maxpool2x2 fc_argmax
           stream_stall cnn_core
           sync2ff spi_slave spi_frame img_buffer rst_sync top_logic clk_rst top_zero7}
foreach f $files { read_verilog [file join $root rtl $f.v] }
# $readmemh uses the bare file names (MEM_DIR = ""); read_mem lets Vivado find them
foreach f {conv1_w_p8 conv1_b conv1_m conv1_n conv2_w_p8 conv2_b conv2_m conv2_n
           conv3_w_p8 conv3_b conv3_m conv3_n fc_w fc_b} {
    read_mem [file join $root rtl mem $f.mem]
}
read_xdc [file join $root constraints project.xdc]

# ---------------------------------------------------------------- implementation
proc synth {args} {
    # same retry as synth_m04.tcl: synthesis can fail at random while reading its own files
    for {set i 1} {$i <= 3} {incr i} {
        if {![catch {synth_design {*}$args} msg]} { return 1 }
        puts "M05_SYNTH_RETRY $i: $msg"
    }
    return 0
}

# no -generic: the RTL defaults are used (MEM_DIR = "", STALL_TEST = 0)
if {![synth -top top_zero7 -part $part]} { fail [list "synth_design failed 3 times"] }
foreach step {opt_design place_design route_design} {
    if {[catch {$step} msg]} { fail [list "$step: $msg"] }
}
write_checkpoint -force $dcp

# ---------------------------------------------------------------- reports
report_utilization -file [rpt util]
report_utilization -hierarchical -file [rpt util_hier]
report_timing_summary -file [rpt timing]
report_clocks -file [rpt clocks]
report_io -file [rpt io]
report_drc -file [rpt drc]
report_methodology -file [rpt methodology]
report_power -file [rpt power]

# ---------------------------------------------------------------- checks
set bad {}

set util [read_text [rpt util]]
note "LUT: [util_used $util {Slice LUTs}]"
note "FF: [util_used $util {Slice Registers}]"
note "DSP: [util_used $util {DSPs}]"
note "BRAM36: [util_used $util {Block RAM Tile}]"
set latches [util_used $util {Register as Latch}]
note "latches: $latches"
if {$latches ne "0"} { lappend bad "latch count is $latches, expected 0" }

# first row of the Design Timing Summary: WNS TNS fail total WHS THS fail total ...
set wns N/A; set tns N/A; set whs N/A; set ths N/A
regexp {WNS\(ns\)[^\n]*\n[-\s]+\n\s*(\S+)\s+(\S+)\s+\S+\s+\S+\s+(\S+)\s+(\S+)} \
    [read_text [rpt timing]] -> wns tns whs ths
note "WNS: $wns ns"
note "TNS: $tns ns"
note "WHS: $whs ns"
note "THS: $ths ns"
foreach {name val} [list WNS $wns WHS $whs] {
    if {![string is double -strict $val]} {
        lappend bad "$name could not be read from the timing report ($val)"
    } elseif {$val < 0} {
        lappend bad "$name is negative: $val ns"
    }
}

set clk [get_clocks -quiet -of_objects [get_pins -quiet -hier -filter {NAME =~ *u_mmcm/CLKOUT0}]]
if {[llength $clk] == 1} {
    note "clk_sys period: [get_property PERIOD $clk] ns (clock $clk on MMCM CLKOUT0)"
} else {
    note "clk_sys period: N/A"
    lappend bad "expected one clock on MMCM CLKOUT0, found [llength $clk]"
}

# unrouted = routable - fully routed
set route [report_route_status -return_string]
if {[regexp {# of routable nets[. ]*:\s*(\d+)} $route -> routable] &&
    [regexp {# of fully routed nets[. ]*:\s*(\d+)} $route -> routed] &&
    [regexp {# of nets with routing errors[. ]*:\s*(\d+)} $route -> rerr]} {
    set unrouted [expr {$routable - $routed}]
    note "unrouted nets: $unrouted (routable $routable, fully routed $routed, routing errors $rerr)"
    if {$unrouted != 0 || $rerr != 0} {
        lappend bad "$unrouted unrouted nets, $rerr nets with routing errors"
    }
} else {
    note "unrouted nets: N/A"
    lappend bad "the route status could not be read"
}

note "critical warnings: [critical_count]"

# expected pin table, kept independent of project.xdc
set pins {
    clk_20m  B13 NONE
    spi_sclk A8  PULLUP
    spi_mosi A6  PULLUP
    spi_miso A7  NONE
    spi_cs_n D9  PULLUP
    done     C9  NONE
    led_r    B11 NONE
    led_g    B10 NONE
    led_b    A10 NONE
}
set n_ports [llength [get_ports]]
if {$n_ports != 9} { lappend bad "the design has $n_ports ports, expected 9" }
foreach {name pin pull} $pins {
    set port [get_ports -quiet $name]
    if {[llength $port] != 1} {
        note "port $name: not found"
        lappend bad "port $name not found"
        continue
    }
    set a_pull [get_property -quiet PULLTYPE $port]
    if {$a_pull eq ""} { set a_pull NONE }
    set want "$pin LVCMOS33 $pull"
    set got  "[get_property PACKAGE_PIN $port] [get_property IOSTANDARD $port] $a_pull"
    set res  [expr {$got eq $want ? "match" : "MISMATCH"}]
    note "port $name: expected $want, actual $got: $res"
    if {$got ne $want} { lappend bad "port $name: expected $want, actual $got" }
}

if {[llength $bad] > 0} { fail $bad }

# ---------------------------------------------------------------- bitstream
if {[catch {write_bitstream -force $bit} msg]} {
    file delete -force $bit
    fail [list "write_bitstream: $msg"]
}
note "critical warnings after write_bitstream: [critical_count]"
close $chk
puts "M05_DONE top WNS=$wns WHS=$whs BIT=$bit"
exit 0
