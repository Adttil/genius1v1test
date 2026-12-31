param([string]$Rustc="rustc", [switch]$Rebuild, [string]$Output="", [switch]$Tactical, [switch]$Ice)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path ".tmp" | Out-Null
$env:TEMP="$PSScriptRoot\.tmp"
$env:TMP=$env:TEMP
if (!$env:LIB) {throw 'Use an x64 Developer PowerShell with MSVC and the Windows SDK.'}
$linker=if (Get-Command lld-link.exe -ErrorAction SilentlyContinue) {'lld-link.exe'} else {'link.exe'}
if ($Rebuild -or !(Test-Path ".tmp/libretaim_core.rlib")){
    $src="extern/v9/crates/retaim-core/src/lib.rs"
    if (!(Test-Path $src)) {throw 'Run python tools/fetch_sources.py first.'}
    & $Rustc --edition 2024 --crate-name retaim_core --crate-type rlib -C opt-level=3 -C target-cpu=native -C panic=abort $src -o ".tmp/libretaim_core.rlib"
    if ($LASTEXITCODE) {throw "core build failed"}
}
if ($Tactical -and $Ice) { throw 'Tactical is for the fixed mirror only.' }
if (!$Output) { $Output = if ($Ice) { "arena_ice.dll" } elseif ($Tactical) { "arena_tactical.dll" } else { "arena_v2.dll" } }
$features = if ($Ice) { @('--cfg','ice') } elseif ($Tactical) { @('--cfg','tactical') } else { @() }
& $Rustc @features --edition 2024 --crate-type cdylib -C opt-level=3 -C target-cpu=native -C "linker=$linker" -C panic=abort --extern "retaim_core=.tmp/libretaim_core.rlib" src/arena_v2.rs -o $Output
if ($LASTEXITCODE) {throw "v2 engine build failed"}
