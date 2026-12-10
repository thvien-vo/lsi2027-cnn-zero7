# M04 step 6: Vivado checks of the M04 RTL on xc7s25csga225-1.
# Usage (from a work folder, e.g. reports/vivado_run/m04_<mode>):
#   vivado -mode batch -nojournal -nolog -source <repo>/scripts/synth_m04.tcl -tclargs <mode>
# mode:
#   core   cnn_core, STALL_TEST = 0, out of context, synth + place + route at clk_sys = 100 MHz;
#          checks that no stall logic is left.
#   stall1 cnn_core, STALL_TEST = 1, synthesis only: positive control for the stall-logic check.
#   top    top_zero7 (MMCM 20 -> 100 MHz), synth + place + route with a minimal XDC (clock on
#          clk_20m only; pin locations come in M05). report_clocks, report_cdc (SPI pins are given
#          a virtual asynchronous clock so that report_cdc sees the crossings), ASYNC_REG cells
#          of the synchronizers, stall-logic check.
# Reports: reports/M04_<mode>_*.rpt and reports/M04_<mode>_checks.txt. Last line: M04_DONE <mode> ...
if {[llength $argv] < 1} {
    puts "Usage: -tclargs <core|stall1|top>"
    exit 1
}
set mode [lindex $argv 0]
set root [file normalize [file join [file dirname [info script]] ..]]
set part xc7s25csga225-1
set rep  [file join $root reports]
file mkdir $rep
set chk  [open [file join $rep M04_${mode}_checks.txt] w]
proc note {fh msg} { puts $fh $msg; puts "M04_CHECK $msg" }

set core_files {line_buffer window3x3 mac_array requant conv3x3 chan_gather maxpool2x2 fc_argmax
                stream_stall cnn_core}
set top_files  {sync2ff spi_slave spi_frame img_buffer rst_sync top_logic clk_rst top_zero7}
set files $core_files
if {$mode eq "top"} { set files [concat $core_files $top_files] }
foreach f $files { read_verilog [file join $root rtl $f.v] }
# $readmemh uses the bare file names (MEM_DIR = ""); read_mem lets Vivado find them
foreach f {conv1_w_p8 conv1_b conv1_m conv1_n conv2_w_p8 conv2_b conv2_m conv2_n
           conv3_w_p8 conv3_b conv3_m conv3_n fc_w fc_b} {
    read_mem [file join $root rtl mem $f.mem]
}

proc synth {args} {
    # Vivado 2022.2 on Windows sometimes fails at random while reading its own files: retry
    for {set i 1} {$i <= 3} {incr i} {
        if {![catch {synth_design {*}$args} msg]} { return 1 }
        puts "M04_SYNTH_RETRY $i: $msg"
    }
    return 0
}

proc stall_check {fh} {
    set cells [get_cells -hier -quiet -filter {NAME =~ *stall* || ORIG_REF_NAME == stream_stall}]
    note $fh "stall cells (NAME =~ *stall* or ORIG_REF_NAME == stream_stall): [llength $cells]"
    set ports [get_ports -quiet -filter {NAME =~ dbg_stall*}]
    if {[llength $ports] > 0} {
        set loads [get_pins -quiet -leaf -filter {DIRECTION == IN} -of [get_nets -quiet -of $ports]]
        note $fh "dbg_stall ports: [llength $ports], leaf input pins driven by them: [llength $loads]"
    } else {
        note $fh "dbg_stall ports: 0 (not a top-level port here)"
    }
    return [llength $cells]
}

proc latch_count {} {
    return [llength [get_cells -hier -quiet -filter {PRIMITIVE_SUBGROUP == latch}]]
}

if {$mode eq "core" || $mode eq "stall1"} {
    set st [expr {$mode eq "stall1" ? 1 : 0}]
    if {![synth -top cnn_core -part $part -mode out_of_context -generic STALL_TEST=$st]} {
        puts "M04_SYNTH_FAILED $mode"; exit 1
    }
    create_clock -name clk_sys -period 10.000 [get_ports clk_sys]
    report_utilization -file [file join $rep M04_${mode}_synth_util.rpt]
    set n_stall [stall_check $chk]
    note $chk "latches after synthesis: [latch_count]"
    if {$mode eq "stall1"} {
        close $chk
        puts "M04_DONE stall1 stall_cells=$n_stall"
        exit 0
    }
    opt_design
    place_design
    route_design
    report_utilization -file [file join $rep M04_core_route_util.rpt]
    report_utilization -hierarchical -file [file join $rep M04_core_route_util_hier.rpt]
    report_timing_summary -file [file join $rep M04_core_route_timing.rpt]
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup]]
    note $chk "WNS clk_sys (routed, OOC): $wns ns"
    close $chk
    puts "M04_DONE core WNS=$wns stall_cells=$n_stall"
    exit 0
}

if {$mode eq "top"} {
    if {![synth -top top_zero7 -part $part]} { puts "M04_SYNTH_FAILED top"; exit 1 }
    # minimal constraints: the 20 MHz board clock; SPI pins on a virtual clock that is
    # asynchronous to every other clock, so that report_cdc analyses the pin -> clk_sys crossings
    create_clock -name clk_20m -period 50.000 [get_ports clk_20m]
    create_clock -name spi_async -period 40.000
    set spi_in [get_ports {spi_sclk spi_mosi spi_cs_n}]
    set_input_delay -clock spi_async 0.000 $spi_in
    set_clock_groups -asynchronous -group [get_clocks spi_async] \
        -group [get_clocks -include_generated_clocks clk_20m]
    report_utilization -file [file join $rep M04_top_synth_util.rpt]
    stall_check $chk
    note $chk "latches after synthesis: [latch_count]"
    opt_design
    place_design
    route_design
    report_utilization -file [file join $rep M04_top_route_util.rpt]
    report_utilization -hierarchical -file [file join $rep M04_top_route_util_hier.rpt]
    report_timing_summary -file [file join $rep M04_top_route_timing.rpt]
    report_clocks -file [file join $rep M04_top_clocks.rpt]
    report_cdc -details -file [file join $rep M04_top_cdc.rpt]
    # the SPI pins only: -from accepts clocks only, so use the virtual clock of the SPI pins
    set clk0 [get_clocks -of [get_pins -hier -filter {NAME =~ *u_mmcm/CLKOUT0}]]
    report_cdc -from [get_clocks spi_async] -to $clk0 -details -file [file join $rep M04_top_cdc_spi.rpt]
    write_checkpoint -force [file join $rep vivado_run M04_top_routed.dcp]
    report_clock_interaction -file [file join $rep M04_top_clock_interaction.rpt]
    # ASYNC_REG flip-flops, and whether each first stage drives its second stage directly
    set ar [get_cells -hier -filter {ASYNC_REG == TRUE}]
    note $chk "ASYNC_REG cells: [llength $ar]"
    foreach c [lsort $ar] {
        set q [get_pins -quiet -filter {REF_PIN_NAME == Q} -of $c]
        set to [get_cells -quiet -of [get_pins -quiet -leaf -filter {DIRECTION == IN} -of [get_nets -of $q]]]
        note $chk "  $c ([get_property REF_NAME $c]) Q -> [lsort $to]"
    }
    set clk_sys_clk [get_clocks -of [get_pins -hier -filter {NAME =~ *u_mmcm/CLKOUT0}]]
    note $chk "clock on MMCM CLKOUT0: $clk_sys_clk period [get_property PERIOD $clk_sys_clk] ns"
    set wns [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup -group $clk_sys_clk]]
    note $chk "WNS clk_sys (routed, top_zero7): $wns ns"
    close $chk
    puts "M04_DONE top WNS=$wns"
    exit 0
}
puts "Unknown mode $mode"
exit 1
