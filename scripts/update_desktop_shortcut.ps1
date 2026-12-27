<# Update only the desktop shortcut pointing to this portable installation. #>
param([string]$Desktop = [Environment]::GetFolderPath('DesktopDirectory'))

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$launcher = (Resolve-Path -LiteralPath (Join-Path $root 'jimaku-studio.exe')).Path
$legacy = Join-Path $root 'VideoCaptioner.exe'
$destination = Join-Path $Desktop 'jimaku-studio.lnk'
$shell = New-Object -ComObject WScript.Shell

if (Test-Path -LiteralPath $destination) {
    if ($shell.CreateShortcut($destination).TargetPath -eq $launcher) {
        Write-Output "Already updated: $destination"
        return
    }
    throw "An unrelated shortcut already exists: $destination"
}
$links = @(Get-ChildItem -LiteralPath $Desktop -Filter 'VideoCaptioner*.lnk' -File |
    Where-Object { $shell.CreateShortcut($_.FullName).TargetPath -eq $legacy })
if ($links.Count -ne 1) {
    throw "Expected one desktop shortcut to $legacy. Found $($links.Count)."
}

$original = $links[0].FullName
$bytes = [IO.File]::ReadAllBytes($original)
Rename-Item -LiteralPath $original -NewName 'jimaku-studio.lnk'
try {
    $link = $shell.CreateShortcut($destination)
    $link.TargetPath = $launcher
    $link.Save()
    if ($shell.CreateShortcut($destination).TargetPath -ne $launcher) {
        throw 'Shortcut verification failed.'
    }
} catch {
    [IO.File]::WriteAllBytes($destination, $bytes)
    Rename-Item -LiteralPath $destination -NewName ([IO.Path]::GetFileName($original))
    throw
}
Write-Output "Updated: $destination -> $launcher"
