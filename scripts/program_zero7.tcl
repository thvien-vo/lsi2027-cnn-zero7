# Load a bitstream into the ZERO7 over JTAG (lost at power-off).
#   vivado -mode batch -nojournal -nolog -source scripts/program_zero7.tcl -tclargs <file.bit>
if {$argc != 1 || ![file exists [lindex $argv 0]]} { puts "usage: -tclargs <file.bit>"; exit 1 }
set bit [file normalize [lindex $argv 0]]
open_hw_manager
connect_hw_server -allow_non_jtag
set target [lindex [get_hw_targets -quiet] 0]
if {$target eq ""} { puts "NO_JTAG_TARGET: cable not found"; exit 2 }
current_hw_target $target
catch { set_property PARAM.FREQUENCY 3000000 $target }   ;# the ZERO7 guide uses 3 MHz
if {[catch {open_hw_target} e]} { puts "NO_JTAG_TARGET: $e"; exit 2 }
set dev [lindex [get_hw_devices -quiet xc7s25*] 0]
if {$dev eq ""} { puts "NO_XC7S25: cable works, FPGA does not answer. Devices: [get_hw_devices -quiet]"; exit 3 }
current_hw_device $dev
refresh_hw_device -update_hw_probes false $dev
set_property PROGRAM.FILE $bit $dev
program_hw_devices $dev
refresh_hw_device -update_hw_probes false $dev
set done [get_property REGISTER.IR.BIT5_DONE $dev]
puts [expr {$done ? "PROGRAM_OK $bit" : "PROGRAM_FAILED: DONE is low"}]
close_hw_manager
exit [expr {!$done}]
