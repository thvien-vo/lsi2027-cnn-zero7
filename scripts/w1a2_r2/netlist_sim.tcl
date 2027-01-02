# Runs tb_netlist and writes one SAIF per image. Only nets of the design scopes are logged,
# not the inside of the UNISIM models. STOP_US > 0 ends the run early (trial of the flow).
set stop [expr {[info exists ::env(STOP_US)] ? $::env(STOP_US) : 0}]
set scopes [list /tb_netlist/dut]
set f [open scopes.txt]
while {[gets $f c] >= 0} {
  set p /tb_netlist/dut
  foreach x [split $c /] {            ;# names with [ ] or . are escaped identifiers
    if {[regexp {^\w+$} $x]} { append p /$x } else { append p "/\\$x " }
  }
  lappend scopes $p
}
close $f
set total 0
proc log_all {} {
  global scopes total
  set total 0
  foreach p $scopes {
    current_scope $p
    set o [get_objects *]
    incr total [llength $o]
    log_saif $o
  }
  puts "LOG_OBJECTS $total in [llength $scopes] scopes"
}
proc phase {} { return [get_value -radix dec /tb_netlist/phase] }
run 3 us
set t 3
for {set i 1} {$i <= 2} {incr i} {
  while {[phase] != $i} { run 100 ns }
  open_saif image$i.saif
  log_all
  while {[phase] == $i} {
    run 10 us; incr t 10
    if {$t % 500 == 3} { puts "PROGRESS image $i t $t us [clock format [clock seconds] -format %H:%M:%S]"; flush stdout }
    if {$stop && $t > $stop} { break }
  }
  close_saif
  if {$stop && $t > $stop} { puts "TRIAL_STOP"; quit }
}
run all
quit
