# ZERO7 board (xc7s25csga225-1) pin & timing constraints for top_zero7_w1a2
# Pin locations from spec/system_spec.md (sections 5-7) & rtl/top_zero7_w1a2.v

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

# SPI is sampled by clk_sys through sync2ff, so there is no setup/hold relation to SCLK.
# Instead of ignoring these paths, bound the pin-to-first-register delay (limits the skew between
# SCLK, MOSI and CS_N to less than one clk_sys cycle) and the register-to-pin delay.
set_max_delay -datapath_only -from [get_ports {spi_sclk spi_mosi spi_cs_n}] 8.000
set_max_delay -datapath_only -from [get_clocks -of_objects [get_pins u_clk_rst/u_mmcm/CLKOUT0]] -to [get_ports {spi_miso done}] 8.000
set_false_path -to [get_ports {led_r led_g led_b}]
