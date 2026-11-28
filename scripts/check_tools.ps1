# Print the version of each tool; print "MISSING <name>" when a tool is not found. Result is saved to reports/tools.txt
$root = Split-Path -Parent $PSScriptRoot
$extra = @('D:\oss-cad-suite\bin','D:\oss-cad-suite\lib','D:\verible\verible-v0.0-4302-gc6b29d62-win64')
$vv = @(Get-Item 'C:\Xilinx\Vivado\*\bin' -ErrorAction SilentlyContinue | ForEach-Object FullName)
foreach ($p in ($extra + $vv)) { if (Test-Path $p) { $env:PATH = "$p;$env:PATH" } }

$checks = @(
  @{n='iverilog';  c='iverilog';  a='-V'},
  @{n='verilator'; c='verilator_bin'; a='--version'},
  @{n='yosys';     c='yosys';     a='-V'},
  @{n='verible-verilog-lint'; c='verible-verilog-lint'; a='--version'},
  @{n='vivado';    c='vivado.bat'; a='-version'},
  @{n='python';    c='python';    a='--version'},
  @{n='cocotb-config'; c='cocotb-config'; a='--version'}
)
$out = @()
foreach ($t in $checks) {
  if (Get-Command $t.c -ErrorAction SilentlyContinue) {
    $line = (& $t.c $t.a 2>&1 | Select-Object -First 1 | Out-String).Trim()
    $out += "$($t.n): $line"
  } else { $out += "MISSING $($t.n)" }
}
New-Item -ItemType Directory -Force "$root\reports" | Out-Null
$out | Out-File -Encoding utf8 "$root\reports\tools.txt"
$out
