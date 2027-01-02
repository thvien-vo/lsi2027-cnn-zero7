# SAIF power of a routed run, activity from the RTL (same method as U1-R4).
# Usage: run_power.ps1 -Run R2_100_xxxxxxxx -Idx 0   (0: one view, 4: four views)
param([Parameter(Mandatory)][ValidatePattern('^R2_100_[a-fA-F0-9]{8}$')][string]$Run,[ValidateRange(0,70)][int]$Idx=4,[string]$VivadoRoot=$env:XILINX_VIVADO)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/tools.ps1"
$b = Get-Zero7VivadoRoot $VivadoRoot
$root = Split-Path (Split-Path $PSScriptRoot)
$runDir = Join-Path $root "reports/W1A2_R2/$Run"
if (-not (Test-Path -LiteralPath "$runDir/routed.dcp" -PathType Leaf)) {
    throw "Missing $runDir/routed.dcp. First run run_vivado.ps1 -Mhz 100."
}
$work=Join-Path $env:TEMP ('R2PWR_'+[guid]::NewGuid().ToString('N').Substring(0,8))
$out="$runDir/saif_rtl_img$Idx"
New-Item -ItemType Directory -Force -Path $work,$out|Out-Null
Copy-Item "$root/rtl/w1a2_r2/*.v","$root/rtl/w1a2_r2/layers.vh","$root/rtl/mem/w1a2_r2/*.mem","$root/tb/w1a2_r2/vec/*.mem","$root/tb/w1a2_r2/tb_power.sv","$PSScriptRoot/power_sim.tcl","$runDir/routed.dcp" $work
Push-Location -LiteralPath $work
try {
 (Get-Content tb_power.sv -Raw).Replace('IDX = 4',"IDX = $Idx") | Set-Content tb_power.sv -Encoding ascii
 & "$b/bin/xvlog.bat" w1a2_core.v w1a2_pe.v rom_bank.v feat_ram.v img_ram.v spi_frame.v spi_slave.v sync2ff.v top_logic_w1a2.v "$b/data/verilog/src/glbl.v" *> compile.log
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 & "$b/bin/xvlog.bat" -sv tb_power.sv *>> compile.log
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 & "$b/bin/xelab.bat" --debug typical --timescale 1ns/1ps -L unisims_ver tb_power glbl -s pwr *> elaborate.log
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 & "$b/bin/xsim.bat" pwr -tclbatch power_sim.tcl *> simulate.log
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 if(-not (Select-String -LiteralPath simulate.log -SimpleMatch 'POWER_PASS' -Quiet)){throw 'workload failed'}
 "open_checkpoint routed.dcp`nread_saif -strip_path tb_power -out_file unmatched.rpt workload.saif`nreport_power -file power_saif.rpt" | Set-Content read.tcl -Encoding ascii
 & "$b/bin/vivado.bat" -mode batch -source read.tcl -nojournal -log power_vivado.log *> console.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
} finally {
 Copy-Item compile.log,elaborate.log,simulate.log,power_saif.rpt,workload.saif,power_vivado.log $out -ErrorAction Continue
 Pop-Location; Write-Output $out
}
Select-String -LiteralPath "$out/simulate.log" -SimpleMatch POWER_PASS
Select-String -LiteralPath "$out/power_saif.rpt" -Pattern 'Total On-Chip|Dynamic \(W\)|Device Static|Nets Matched'
