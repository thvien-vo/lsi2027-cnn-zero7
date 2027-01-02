# Functional simulation of a routed 100 MHz run through the SPI pins, with one SAIF per image, then
# report_power with these SAIF files. Usage: run_netlist.ps1 -Run R2_100_xxxxxxxx [-StopUs 30]
param([Parameter(Mandatory)][ValidatePattern('^R2_100_[a-fA-F0-9]{8}$')][string]$Run,[ValidateRange(0,1000000)][int]$StopUs=0,[string]$VivadoRoot=$env:XILINX_VIVADO)
$ErrorActionPreference='Stop'
. "$PSScriptRoot/tools.ps1"
$b = Get-Zero7VivadoRoot $VivadoRoot
$root = Split-Path (Split-Path $PSScriptRoot)
$runDir = Join-Path $root "reports/W1A2_R2/$Run"
if (-not (Test-Path -LiteralPath "$runDir/routed.dcp" -PathType Leaf)) {
    throw "Missing $runDir/routed.dcp. First run run_vivado.ps1 -Mhz 100."
}
$work=Join-Path $env:TEMP ('R2NET_'+[guid]::NewGuid().ToString('N').Substring(0,8))
New-Item -ItemType Directory -Path $work|Out-Null
Copy-Item "$runDir/routed.dcp","$PSScriptRoot/netlist.tcl","$PSScriptRoot/netlist_sim.tcl","$root/tb/w1a2_r2/tb_netlist.sv","$root/tb/w1a2_r2/vec/*.mem" $work
Write-Output $work
Push-Location -LiteralPath $work
$previousStop = $env:STOP_US
$env:STOP_US=$StopUs
try {
 & "$b/bin/vivado.bat" -mode batch -source netlist.tcl -nojournal *> export.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 (Get-Content netlist.v -Raw).Replace("MMCME2_ADV","MMCM_STUB") | Set-Content netlist.v -Encoding ascii
 & "$b/bin/xvlog.bat" netlist.v "$b/data/verilog/src/glbl.v" *> xvlog.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 & "$b/bin/xvlog.bat" -sv tb_netlist.sv *>> xvlog.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 & "$b/bin/xelab.bat" -O3 -debug typical -L unisims_ver tb_netlist glbl -s net *> xelab.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 & "$b/bin/xsim.bat" net -tclbatch netlist_sim.tcl *> netlist_sim.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
 if($StopUs -eq 0){
  if (-not (Select-String -LiteralPath netlist_sim.txt -SimpleMatch 'NETLIST_PASS 2 images' -Quiet)) { throw "Netlist check failed in $work" }
  $out="$runDir"
  Copy-Item netlist_sim.txt,xelab.txt $out
  "open_checkpoint routed.dcp`nforeach i {1 2} {`nreset_switching_activity -all`nread_saif -strip_path tb_netlist/dut -out_file unmatched`$i.rpt image`$i.saif`nreport_power -file power_saif_netlist_image`$i.rpt`n}" | Set-Content read.tcl -Encoding ascii
  & "$b/bin/vivado.bat" -mode batch -source read.tcl -nojournal *> power.txt
  if ($LASTEXITCODE -ne 0) { throw "Vivado tool failed. Check logs in $work" }
  Copy-Item power_saif_netlist_image*.rpt,image*.saif,power.txt $out
 }
 $summary = Get-Content netlist_sim.txt -Tail 25
} finally {
 Pop-Location
 $env:STOP_US = $previousStop
}
Write-Output $summary
