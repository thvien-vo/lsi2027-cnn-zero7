# ZERO7 board (xc7s25csga225-1) pin & timing constraints for top_zero7_l02
# Pin locations from spec/system_spec.md (sections 5-7) & rtl/l02/top_zero7_l02.v

set_property CFGBVS VCCO [current_design]
set_property CONFIG_VOLTAGE 3.3 [current_design]

# 20 MHz board clock (Bank 14, MRCC pin B13)
set_property -dict {PACKAGE_PIN B13 IOSTANDARD LVCMOS33} [get_ports clk_20m]
create_clock -name clk_20m -period 50.000 [get_ports clk_20m]

# Raspberry Pi 5 SPI0 + done (async to clk_sys; synchronized by sync2ff)
set_property -dict {PACKAGE_PIN A8  IOSTANDARD LVCMOS33} [get_ports spi_sclk]
set_property -dict {PACKAGE_PIN A6  IOSTANDARD LVCMOS33} [get_ports spi_mosi]
set_property -dict {PACKAGE_PIN A7  IOSTANDARD LVCMOS33} [get_ports spi_miso]
set_property -dict {PACKAGE_PIN D9  IOSTANDARD LVCMOS33} [get_ports spi_cs_n]
set_property -dict {PACKAGE_PIN C9  IOSTANDARD LVCMOS33} [get_ports done]

# Board LEDs (D8 red, D9 green, D3 blue)
set_property -dict {PACKAGE_PIN B11 IOSTANDARD LVCMOS33} [get_ports led_r]
set_property -dict {PACKAGE_PIN B10 IOSTANDARD LVCMOS33} [get_ports led_g]
set_property -dict {PACKAGE_PIN A10 IOSTANDARD LVCMOS33} [get_ports led_b]

# Virtual clock for asynchronous SPI inputs (matches scripts/synth_l02.tcl & synth_m04.tcl)
create_clock -name spi_async -period 40.000
set spi_in [get_ports {spi_sclk spi_mosi spi_cs_n}]
set_input_delay -clock spi_async 0.000 $spi_in
set_clock_groups -asynchronous -group [get_clocks spi_async] -group [get_clocks -include_generated_clocks clk_20m]
set_false_path -to [get_ports {spi_miso done led_r led_g led_b}]
