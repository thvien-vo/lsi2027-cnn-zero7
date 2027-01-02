# Run in a short temporary path. The last output is the run directory under reports/W1A2_R2.
param([ValidateSet(100,120)][int]$Mhz=100, [string]$VivadoRoot=$env:XILINX_VIVADO)
$ErrorActionPreference = 'Stop'
. "$PSScriptRoot/tools.ps1"
$b = Get-Zero7VivadoRoot $VivadoRoot
$root = Split-Path (Split-Path $PSScriptRoot)
$runId = "R2_${Mhz}_" + [guid]::NewGuid().ToString('N').Substring(0,8)
$work = Join-Path $env:TEMP $runId
$result = Join-Path $root "reports/W1A2_R2/$runId"
New-Item -ItemType Directory -Path $work,$result | Out-Null
Copy-Item -Path "$root/rtl/w1a2_r2/*.v","$root/rtl/w1a2_r2/*.vh","$root/rtl/mem/w1a2_r2/*.mem","$PSScriptRoot/zero7_w1a2.xdc","$PSScriptRoot/run.tcl" -Destination $work
Push-Location -LiteralPath $work
try {
    $options = @('-mode','batch','-source','run.tcl','-nojournal','-log','vivado.log')
    if ($Mhz -eq 120) { $options += @('-tclargs','W1A2_CLK120') }
    Invoke-Zero7Tool "$b/bin/vivado.bat" $options 'console.txt'
    if (-not (Test-Path -LiteralPath 'top_zero7_w1a2.bit') -or
        -not (Select-String -LiteralPath 'summary.txt' -SimpleMatch 'TIMING_MET' -Quiet)) {
        throw "Incomplete implementation. Check $work/vivado.log"
    }
} finally {
    try {
        Get-ChildItem -File -Path '*.v','*.vh','*.mem','*.xdc','*.tcl','*.rpt','*.dcp','*.bit','*.log','*.txt' |
            Copy-Item -Destination $result -ErrorAction Continue
    } finally { Pop-Location }
}
if (-not (Test-Path -LiteralPath "$result/routed.dcp") -or -not (Test-Path -LiteralPath "$result/top_zero7_w1a2.bit")) {
    throw "Missing build outputs in $result. Check $work"
}
Write-Output $result
