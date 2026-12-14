$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
$env:CARGO_TARGET_DIR = 'C:\Users\user\AppData\Local\Temp\opencode\tensorhive_target'
& cargo build --release 2>&1 | Select-Object -Last 20
Write-Host ("exit: " + $LASTEXITCODE)
if (Test-Path "$env:CARGO_TARGET_DIR\release\tensorhive.exe") {
  Copy-Item "$env:CARGO_TARGET_DIR\release\tensorhive.exe" '.\tensorhive.exe' -Force
  Get-Item '.\tensorhive.exe' | Select-Object Name, Length
}
