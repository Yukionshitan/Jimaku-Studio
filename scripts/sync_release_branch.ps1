<#
.SYNOPSIS
    一键从测试分支 (main) 同步运行必要文件到精简发布分支 (release)。

.EXAMPLE
    .\scripts\sync_release_branch.ps1
    .\scripts\sync_release_branch.ps1 -Tag v1.4.0
    .\scripts\sync_release_branch.ps1 -DryRun
    .\scripts\sync_release_branch.ps1 -Tag v1.4.0 -Push
#>
param(
    [string]$Source = "main",
    [string]$Target = "release",
    [string]$Tag = "",
    [string]$Message = "",
    [switch]$AllowDirty,
    [switch]$DryRun,
    [switch]$Push,
    [string]$Remote = "origin"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot "runtime\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "未找到内置 Python 运行时: $PythonExe"
}

$ArgsList = @(
    "-B", "-X", "utf8",
    (Join-Path $PSScriptRoot "sync_release_branch.py"),
    "--source", $Source,
    "--target", $Target,
    "--remote", $Remote
)
if ($Tag) { $ArgsList += @("--tag", $Tag) }
if ($Message) { $ArgsList += @("--message", $Message) }
if ($AllowDirty) { $ArgsList += "--allow-dirty" }
if ($DryRun) { $ArgsList += "--dry-run" }
if ($Push) { $ArgsList += "--push" }

& $PythonExe @ArgsList
exit $LASTEXITCODE
