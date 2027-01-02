# routed.dcp -> functional netlist, and the list of its non-primitive scopes for log_saif
open_checkpoint routed.dcp
set_property SIM_COLLISION_CHECK NONE [get_cells -hier -filter {REF_NAME == RAMB36E1}]
write_verilog -force -mode funcsim netlist.v
set f [open scopes.txt w]
foreach c [get_cells -hier -filter {IS_PRIMITIVE == 0}] { puts $f $c }
close $f
