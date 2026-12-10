# L02: Vivado checks of the logic gate network on xc7s25csga225-1 (same flow as scripts/synth_m04.tcl).
# Usage (from a work folder, e.g. reports/vivado_run/l02_<mode>, after python python/l02_gen_rtl.py):
#   vivado -mode batch -nojournal -nolog -source <repo>/scripts/synth_l02.tcl -tclargs <core|top>
# mode:
#   core   lgn_core, out of context, synth + place + route at clk_sys = 100 MHz
#   top    top_zero7_l02 (MMCM 20 -> 100 MHz, SPI, image buffer, lgn_core, LEDs), synth + place +
#          route with the minimal XDC of M04 (clock on clk_20m; SPI pins on a virtual asynchronous
#          clock; pin locations come in M05)
# Reports: reports/L02_<mode>_*.rpt and reports/L02_<mode>_checks.txt. Last line: L02_DONE <mode> ...
if {[llength $argv] < 1} {
    puts "Usage: -tclargs <core|top>"
    exit 1
}
set mode [lindex $argv 0]
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep
set chk  [open [file join $rep L02_${mode}_checks.txt] w]
proc note {fh msg} { puts $fh $msg; puts "L02_CHECK $msg" }

read_verilog [file join $root rtl line_buffer.v]
read_verilog [file join $root rtl window3x3.v]
read_verilog [file join $root rtl l02 orpool2.v]
read_verilog [file join $root rtl l02 pad1.v]
read_verilog [file join $root rtl l02 lgn_core.v]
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
    if {![synth -top lgn_core -part $part -mode out_of_context]} { puts "L02_SYNTH_FAILED core"; exit 1 }
    create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
    report_utilization -file [file join $rep L02_core_synth_util.rpt]
    note $chk "latches after synthesis: [latch_count]"
    opt_design
    place_design
    route_design
    report_utilization -file [file join $rep L02_core_route_util.rpt]
    report_utilization -hierarchical -file [file join $rep L02_core_route_util_hier.rpt]
    report_timing_summary -file [file join $rep L02_core_route_timing.rpt]
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
    note $chk "DSP48 cells: [dsp_count]"
    note $chk "WNS clk_sys (routed, OOC): $wns ns"
    close $chk
    puts "L02_DONE core WNS=$wns"
    exit 0
}

if {$mode eq "top"} {
    if {![synth -top top_zero7_l02 -part $part]} { puts "L02_SYNTH_FAILED top"; exit 1 }
    create_clock -name clk_20m -period 50.000 [get_ports clk_20m]
    create_clock -name spi_async -period 40.000
    set spi_in [get_ports {spi_sclk spi_mosi spi_cs_n}]
    set_input_delay -clock spi_async 0.000 $spi_in
    set_clock_groups -asynchronous -group [get_clocks spi_async] \
        -group [get_clocks -include_generated_clocks clk_20m]
    report_utilization -file [file join $rep L02_top_synth_util.rpt]
    note $chk "latches after synthesis: [latch_count]"
    opt_design
    place_design
    route_design
    report_utilization -file [file join $rep L02_top_route_util.rpt]
    report_utilization -hierarchical -file [file join $rep L02_top_route_util_hier.rpt]
    report_timing_summary -file [file join $rep L02_top_route_timing.rpt]
    report_clocks -file [file join $rep L02_top_clocks.rpt]
    report_cdc -details -file [file join $rep L02_top_cdc.rpt]
    set clk_sys_clk [get_clocks -of [get_pins -hier -filter {NAME =~ *u_mmcm/CLKOUT0}]]
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup -group $clk_sys_clk]]
    note $chk "DSP48 cells: [dsp_count]"
    note $chk "WNS clk_sys (routed, top_zero7_l02): $wns ns"
    close $chk
    puts "L02_DONE top WNS=$wns"
    exit 0
}
puts "Unknown mode $mode"
exit 1
