param([string]$Rustc="rustc", [switch]$Rebuild, [string]$Output="arena.dll")
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path ".tmp" | Out-Null
$env:TEMP="$PSScriptRoot\.tmp"
$env:TMP=$env:TEMP
if (!$env:LIB) {throw 'Use an x64 Developer PowerShell with MSVC and the Windows SDK.'}
if (!(Test-Path 'extern/v9/crates/retaim-core/src/lib.rs')) {throw 'Run python tools/fetch_sources.py first.'}
$linker=if (Get-Command lld-link.exe -ErrorAction SilentlyContinue) {'lld-link.exe'} else {'link.exe'}
foreach($v in 9,7){
    $name=if($v -eq 9){"retaim_core"}else{"old_core"}
    if ($Rebuild -or !(Test-Path ".tmp/lib$name.rlib")){
        & $Rustc --edition 2024 --crate-name $name --crate-type rlib -C opt-level=3 -C target-cpu=native -C panic=abort "extern/v$v/crates/retaim-core/src/lib.rs" -o ".tmp/lib$name.rlib"
        if ($LASTEXITCODE) {throw "core build failed"}
    }
}
$opt=@()
if(Test-Path "src/worlds.rs"){$opt=@("--cfg","search")}
& $Rustc --edition 2024 --crate-type cdylib -C opt-level=3 -C target-cpu=native -C "linker=$linker" -C panic=abort @opt --extern "retaim_core=.tmp/libretaim_core.rlib" --extern "old_core=.tmp/libold_core.rlib" src/arena.rs -o $Output
if ($LASTEXITCODE) {throw "engine build failed"}
