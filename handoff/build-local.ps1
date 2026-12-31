param([string]$Rustc = "rustc")
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $project
$compiler = (Get-Command $Rustc -CommandType Application).Source
if (-not $env:LIB) {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path -LiteralPath $vswhere)) { throw "Run in x64 Developer PowerShell with MSVC and the Windows SDK." }
    $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (-not $vs) { throw "Install Visual Studio Build Tools, C++ x64 tools and Windows SDK." }
    & (Join-Path $vs "Common7\Tools\Launch-VsDevShell.ps1") -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
}
Set-Location -LiteralPath $project
& (Join-Path $project 'build_v2.ps1') -Ice -Rustc $compiler -Rebuild
if ($LASTEXITCODE -ne 0) { throw 'Native build failed' }
