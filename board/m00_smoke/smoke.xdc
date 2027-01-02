# Constraints for smoke_top. Pins checked against the ZERO7 FPGA connection table (261109_001).

# 20 MHz oscillator (CLK20M, X1)
set_property -dict { PACKAGE_PIN B13 IOSTANDARD LVCMOS33 } [get_ports { clk }]
create_clock -period 50.000 -name clk [get_ports { clk }]

# RP_GPIO27 (J6), input from the Raspberry Pi
set_property -dict { PACKAGE_PIN A4 IOSTANDARD LVCMOS33 } [get_ports { rp_gpio27 }]

# GPIO_LED1 (D5) and GPIO_LED2 (D6)
set_property -dict { PACKAGE_PIN R3 IOSTANDARD LVCMOS33 } [get_ports { led1 }]
set_property -dict { PACKAGE_PIN R2 IOSTANDARD LVCMOS33 } [get_ports { led2 }]

# Configuration bank voltage (CFGBVS pin is tied to VCC3V3)
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

# Unused FPGA pins must not pull any Raspberry Pi GPIO
set_property BITSTREAM.CONFIG.UNUSEDPIN Pullnone [current_design]
