# Windows: ./scripts/w1a2_r3/run_vivado.ps1 -Mhz 100      results in reports/W1A2_R3/vivado_<MHz>/
param([ValidateSet(100, 120)][int]$Mhz = 100, [string]$Vivado = "vivado")
$ErrorActionPreference = "Stop"
$root = Resolve-Path "$PSScriptRoot/../.."; $d = "$root/reports/W1A2_R3/vivado_$Mhz"
if (Test-Path $d) { Remove-Item $d -Recurse -Force }; New-Item $d -ItemType Directory | Out-Null
Copy-Item "$root/rtl/w1a2_r3/*.v", "$root/rtl/w1a2_r3/*.vh", "$root/rtl/mem/w1a2_r3/*.mem", "$root/scripts/w1a2_r2/zero7_w1a2.xdc", "$root/scripts/w1a2_r3/run.tcl" $d
foreach ($f in "rom_bank", "feat_ram", "spi_slave", "sync2ff", "rst_sync", "clk_rst") { Copy-Item "$root/rtl/w1a2_r2/$f.v" $d }
Push-Location $d
try {
  $a = @("-mode", "batch", "-source", "run.tcl", "-nojournal", "-log", "vivado.log")
  if ($Mhz -eq 120) { $a += @("-tclargs", "W1A2_CLK120") }
  & $Vivado @a | Out-Null
  if ($LASTEXITCODE) { Select-String ERROR vivado.log | Select-Object -First 10; exit 1 }
  Get-Content summary.txt
} finally { Pop-Location }
