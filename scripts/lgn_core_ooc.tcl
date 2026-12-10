# L02 now selects the four-block CLGN and runs through post-route reports.
# Usage: vivado -mode batch -source scripts/lgn_core_ooc.tcl -tclargs b0_ep181
source [file join [file dirname [file normalize [info script]]] clgn_ooc.tcl]
