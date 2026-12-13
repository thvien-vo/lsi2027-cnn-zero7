# Vivado 2022.2 full-board (non-OOC) synth + place + route + bitstream for top_zero7_l02
# CLGN k=256 2-Model Sequential Ensemble (PAR=1, Unified Ping-Pong RAM, 0 DSP).
# Target: ZERO7 xc7s25csga225-1 (45 BRAM, 0 DSP, 20 MHz -> 100 MHz MMCM).
#
# Run from the repository root:
#   vivado -mode batch -source scripts/build_clgn_k256_ens2_zero7.tcl

set script_dir [file dirname [file normalize [info script]]]
set repo_root  [file normalize [file join $script_dir ..]]
cd $repo_root

set rep [file join reports CLGN_K256_ENS2]
file mkdir $rep
set chk [open [file join $rep ens2_zero7_checks.txt] w]
proc note {fh msg} { puts $fh $msg; puts "ZERO7_ENS2_CHECK $msg" }
proc latch_count {} { return [llength [get_cells -hier -quiet -filter {PRIMITIVE_SUBGROUP == latch}]] }
proc dsp_count {} { return [llength [get_cells -hier -quiet -filter {REF_NAME =~ DSP48*}]] }

# 2-Model Sequential Ensemble core + on-chip hash-wire generator + dual YCoCg-R encoder
read_verilog rtl/l02p_ens2/lgnp_wire_gen.v
read_verilog rtl/l02p_ens2/lgnp_ens2_mem.v
read_verilog rtl/mem/l02p_ens2/lgnp_enc.v
read_verilog rtl/l02p_ens2/lgnp_core.v

# Board system, SPI slave/framing, image buffer, MMCM clock/reset, and ZERO7 top wrapper
read_verilog rtl/sync2ff.v
read_verilog rtl/spi_slave.v
read_verilog rtl/spi_frame.v
read_verilog rtl/img_buffer.v
read_verilog rtl/rst_sync.v
read_verilog rtl/clk_rst.v
read_verilog rtl/l02/top_logic_l02.v
read_verilog rtl/l02/top_zero7_l02.v

read_mem {
    rtl/mem/l02p_ens2/tree_b0.mem
    rtl/mem/l02p_ens2/tree_b1.mem
    rtl/mem/l02p_ens2/tree_b2.mem
    rtl/mem/l02p_ens2/tree_b3.mem
    rtl/mem/l02p_ens2/head_b0.mem
    rtl/mem/l02p_ens2/head_b1.mem
    rtl/mem/l02p_ens2/head_b2.mem
}
read_xdc spec/zero7_pins.xdc

set_param general.maxThreads 4
synth_design -top top_zero7_l02 -part xc7s25csga225-1 -include_dirs {rtl/mem/l02p_ens2} -verilog_define L02P -verilog_define SYNTHESIS

report_utilization -file [file join $rep synth_util.rpt]
note $chk "latches after synthesis: [latch_count]"

opt_design
place_design
route_design

report_route_status -file [file join $rep route_status.rpt]
report_utilization -file [file join $rep route_util.rpt]
report_utilization -hierarchical -file [file join $rep route_util_hier.rpt]
report_timing_summary -delay_type min_max -report_unconstrained -file [file join $rep route_timing.rpt]
report_clocks -file [file join $rep clocks.rpt]
report_cdc -details -file [file join $rep cdc.rpt]
report_drc -file [file join $rep drc.rpt]
report_power -file [file join $rep power_vectorless.rpt]
write_checkpoint -force [file join $rep top_zero7_k256_ens2_routed.dcp]
write_bitstream -force [file join $rep top_zero7_k256_ens2.bit]

set clk0 [get_clocks -of [get_pins -hier -filter {NAME =~ *u_mmcm/CLKOUT0}]]
set wns  [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -setup -group $clk0]]
set whs  [get_property SLACK [get_timing_paths -max_paths 1 -nworst 1 -hold -group $clk0]]
note $chk "DSP48 cells: [dsp_count]"
note $chk "MMCM cells: [llength [get_cells -hier -quiet -filter {REF_NAME =~ MMCME2*}]]"
note $chk "WNS clk_sys (routed, full board top_zero7_l02): $wns ns"
note $chk "WHS clk_sys (routed, full board top_zero7_l02): $whs ns"
close $chk
puts "ZERO7_ENS2_FULL_BOARD_DONE WNS=$wns WHS=$whs"
exit 0
