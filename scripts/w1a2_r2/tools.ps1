# Helper functions shared by the Windows implementation and simulation scripts.
function Get-Zero7VivadoRoot {
    param([string]$Install)
    if (-not $Install) {
        $tool = Get-Command vivado.bat -ErrorAction SilentlyContinue
        if ($tool) { $Install = Split-Path (Split-Path $tool.Source) }
    }
    if (-not $Install -or -not (Test-Path -LiteralPath "$Install/bin/vivado.bat" -PathType Leaf)) {
        throw 'Set XILINX_VIVADO or use -VivadoRoot with the Vivado installation directory.'
    }
    return (Resolve-Path -LiteralPath $Install).Path
}

function Invoke-Zero7Tool {
    param([string]$Program, [string[]]$Arguments, [string]$Log)
    & $Program @Arguments *> $Log
    if ($LASTEXITCODE -ne 0) { throw "$Program exited with code $LASTEXITCODE. See $PWD/$Log" }
}
