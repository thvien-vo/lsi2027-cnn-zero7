# L02: Vivado checks of the logic gate network on xc7s25csga225-1 (same flow as scripts/synth_m04.tcl).
# Usage (from a work folder, e.g. reports/vivado_run/l02_<mode>, after python python/l02_gen_rtl.py):
#   vivado -mode batch -nojournal -nolog -source <repo>/scripts/synth_l02.tcl -tclargs <core|top|core_p|top_p>
# mode:
#   core   lgn_core, out of context, synth + place + route at clk_sys = 100 MHz
#   top    top_zero7_l02 (MMCM 20 -> 100 MHz, SPI, image buffer, lgn_core, LEDs), synth + place +
#          route with the minimal XDC of M04 (clock on clk_20m; SPI pins on a virtual asynchronous
#          clock; pin locations come in M05)
#   core_p, top_p   the same with the BRAM-programmed core rtl/l02p/lgnp_core.v and the network
#          packed in rtl/mem/l02p (python python/l02p_pack.py --json rtl/mem/l02p/lgnp.json)
# Reports: reports/L02_<mode>_*.rpt and reports/L02_<mode>_checks.txt. Last line: L02_DONE <mode> ...
if {[llength $argv] < 1} {
    puts "Usage: -tclargs <core|top|core_p|top_p>"
    exit 1
}
set tag  [lindex $argv 0]
set l02p [string match *_p $tag]
set mode [string map {_p ""} $tag]
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep
set chk  [open [file join $rep L02_${tag}_checks.txt] w]
proc note {fh msg} { puts $fh $msg; puts "L02_CHECK $msg" }

set sargs {}
if {$l02p} {
    set mem [file join $root rtl mem l02p]
    read_verilog [file join $root rtl l02p lgnp_mem.v]
    read_verilog [file join $mem lgnp_enc.v]
    read_verilog [file join $root rtl l02p lgnp_core.v]
    read_mem [list [file join $mem lgnp_tree.mem] [file join $mem lgnp_head.mem]]
    set sargs [list -include_dirs [list $mem] -verilog_define L02P]
} else {
    read_verilog [file join $root rtl line_buffer.v]
    read_verilog [file join $root rtl window3x3.v]
    read_verilog [file join $root rtl l02 orpool2.v]
    read_verilog [file join $root rtl l02 pad1.v]
    read_verilog [file join $root rtl l02 lgn_core.v]
}
if {$mode eq "top"} {
    foreach f {sync2ff spi_slave spi_frame img_buffer rst_sync clk_rst} {
        read_verilog [file join $root rtl $f.v]
    }
    read_verilog [file join $root rtl l02 top_logic_l02.v]
    read_verilog [file join $root rtl l02 top_zero7_l02.v]
}

proc synth {args} {
    # Vivado 2022.2 on Windows sometimes fails at random while reading its own files: retry
    for {set i 1} {$i <= 3} {incr i} {
        if {![catch {synth_design {*}$args} msg]} { return 1 }
        puts "L02_SYNTH_RETRY $i: $msg"
    }
    return 0
}

proc latch_count {} {
    return [llength [get_cells -hier -quiet -filter {PRIMITIVE_SUBGROUP == latch}]]
}

proc dsp_count {} {
    return [llength [get_cells -hier -quiet -filter {REF_NAME =~ DSP48*}]]
}

if {$mode eq "core"} {
    set ctop [expr {$l02p ? "lgnp_core" : "lgn_core"}]
    if {![synth -top $ctop -part $part -mode out_of_context {*}$sargs]} { puts "L02_SYNTH_FAILED $tag"; exit 1 }
    create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
    report_utilization -file [file join $rep L02_${tag}_synth_util.rpt]
    note $chk "latches after synthesis: [latch_count]"
    opt_design
    place_design
    route_design
    report_utilization -file [file join $rep L02_${tag}_route_util.rpt]
    report_utilization -hierarchical -file [file join $rep L02_${tag}_route_util_hier.rpt]
    report_timing_summary -file [file join $rep L02_${tag}_route_timing.rpt]
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
    note $chk "DSP48 cells: [dsp_count]"
    note $chk "WNS clk_sys (routed, OOC): $wns ns"
    close $chk
    puts "L02_DONE $tag WNS=$wns"
    exit 0
}

if {$mode eq "top"} {
    if {![synth -top top_zero7_l02 -part $part {*}$sargs]} { puts "L02_SYNTH_FAILED $tag"; exit 1 }
    create_clock -name clk_20m -period 50.000 [get_ports clk_20m]
    create_clock -name spi_async -period 40.000
    set spi_in [get_ports {spi_sclk spi_mosi spi_cs_n}]
    set_input_delay -clock spi_async 0.000 $spi_in
    set_clock_groups -asynchronous -group [get_clocks spi_async] \
        -group [get_clocks -include_generated_clocks clk_20m]
    report_utilization -file [file join $rep L02_${tag}_synth_util.rpt]
    note $chk "latches after synthesis: [latch_count]"
    opt_design
    place_design
    route_design
    report_utilization -file [file join $rep L02_${tag}_route_util.rpt]
    report_utilization -hierarchical -file [file join $rep L02_${tag}_route_util_hier.rpt]
    report_timing_summary -file [file join $rep L02_${tag}_route_timing.rpt]
    report_clocks -file [file join $rep L02_${tag}_clocks.rpt]
    report_cdc -details -file [file join $rep L02_${tag}_cdc.rpt]
    set clk_sys_clk [get_clocks -of [get_pins -hier -filter {NAME =~ *u_mmcm/CLKOUT0}]]
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup -group $clk_sys_clk]]
    note $chk "DSP48 cells: [dsp_count]"
    note $chk "WNS clk_sys (routed, top_zero7_l02): $wns ns"
    close $chk
    puts "L02_DONE $tag WNS=$wns"
    exit 0
}
puts "Unknown mode $mode"
exit 1
