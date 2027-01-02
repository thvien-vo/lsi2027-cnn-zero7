# Project constraints for top_zero7 (ZERO7 board, xc7s25csga225-1), spec sections 5-7.
# Pins follow the spec and the ZERO7 FPGA connection table. Zero7.xdc is not used for the
# locations because it has known errors (for example A19 for GPIO6; the real pin is A10).

# ---------------------------------------------------------------- pins
# 20 MHz oscillator
set_property -dict { PACKAGE_PIN B13 IOSTANDARD LVCMOS33 } [get_ports { clk_20m }]

# SPI0 of the Raspberry Pi (the Pi is the master). The pull-ups hold the inputs at a defined
# level, with the FPGA deselected, while the Pi does not drive them.
set_property -dict { PACKAGE_PIN A8  IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { spi_sclk }]
set_property -dict { PACKAGE_PIN A6  IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { spi_mosi }]
set_property -dict { PACKAGE_PIN D9  IOSTANDARD LVCMOS33 PULLUP TRUE } [get_ports { spi_cs_n }]
set_property -dict { PACKAGE_PIN A7  IOSTANDARD LVCMOS33 } [get_ports { spi_miso }]

# Completion signal, GPIO25
set_property -dict { PACKAGE_PIN C9  IOSTANDARD LVCMOS33 } [get_ports { done }]

# LEDs: GPIO19 (D8 red), GPIO13 (D9 green), GPIO6 (D3 blue)
set_property -dict { PACKAGE_PIN B11 IOSTANDARD LVCMOS33 } [get_ports { led_r }]
set_property -dict { PACKAGE_PIN B10 IOSTANDARD LVCMOS33 } [get_ports { led_g }]
set_property -dict { PACKAGE_PIN A10 IOSTANDARD LVCMOS33 } [get_ports { led_b }]

# ---------------------------------------------------------------- timing
# Board clock only: Vivado derives the 100 MHz MMCM output clock (clk_sys) from it.
create_clock -name clk_20m -period 50.000 [get_ports { clk_20m }]

# SPI inputs are asynchronous to clk_sys and enter through 2-FF synchronizers (sync2ff).
set_false_path -from [get_ports { spi_sclk spi_mosi spi_cs_n }]

# Outputs have no clock relation with the receiver (oversampled SPI, level signals, LEDs).
set_false_path -to [get_ports { spi_miso done led_r led_g led_b }]

# ---------------------------------------------------------------- configuration
set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

# Unused FPGA pins must not pull any Raspberry Pi GPIO
set_property BITSTREAM.CONFIG.UNUSEDPIN Pullnone [current_design]
