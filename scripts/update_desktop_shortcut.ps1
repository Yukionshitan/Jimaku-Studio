<# Update only the desktop shortcut pointing to this portable installation. #>
param([string]$Desktop = [Environment]::GetFolderPath('DesktopDirectory'))

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$launcher = (Resolve-Path -LiteralPath (Join-Path $root 'jimaku-studio.exe')).Path
$icon = (Resolve-Path -LiteralPath (Join-Path $root 'app\assets\jimaku-studio.ico')).Path + ',0'
$appId = 'JimakuStudio.Desktop'  # Same ID as app.qt_runtime.configure_windows_taskbar
$legacy = Join-Path $root 'VideoCaptioner.exe'
$Desktop = (Resolve-Path -LiteralPath $Desktop).Path
$destination = Join-Path $Desktop 'jimaku-studio.lnk'
$shell = New-Object -ComObject WScript.Shell
$folder = (New-Object -ComObject Shell.Application).NameSpace($Desktop)

if (Test-Path -LiteralPath $destination) {
    $link = $shell.CreateShortcut($destination)
    if ($link.TargetPath -ne $launcher) {
        throw "An unrelated shortcut already exists: $destination"
    }
    if ($link.IconLocation -eq $icon -and
        $folder.ParseName('jimaku-studio.lnk').ExtendedProperty('System.AppUserModel.ID') -eq $appId) {
        Write-Output "Already updated: $destination"
        return
    }
    $original = $destination
} else {
    $links = @(Get-ChildItem -LiteralPath $Desktop -Filter 'VideoCaptioner*.lnk' -File |
        Where-Object { $shell.CreateShortcut($_.FullName).TargetPath -eq $legacy })
    if ($links.Count -ne 1) {
        throw "Expected one desktop shortcut to $legacy. Found $($links.Count)."
    }
    $original = $links[0].FullName
}

# WScript.Shell handles the icon but cannot assign the taskbar grouping ID.
if (-not ('JimakuShortcut' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class JimakuShortcut {
    [StructLayout(LayoutKind.Sequential)]
    struct PropertyKey { public Guid Format; public uint Id; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct StringVariant { public ulong Type; public string Value; public IntPtr Padding; }

    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IPropertyStore {
        void GetCount(out uint count);
        void GetAt(uint index, out PropertyKey key);
        void GetValue(ref PropertyKey key, IntPtr value);
        void SetValue(ref PropertyKey key, [In] ref StringVariant value);
        void Commit();
    }
    [DllImport("shell32.dll", CharSet = CharSet.Unicode, ExactSpelling = true, PreserveSig = false)]
    static extern void SHGetPropertyStoreFromParsingName(string path, IntPtr context, uint flags,
        ref Guid iid, out IPropertyStore store);

    public static void SetAppId(string path, string appId) {
        Guid iid = typeof(IPropertyStore).GUID;
        IPropertyStore store;
        SHGetPropertyStoreFromParsingName(path, IntPtr.Zero, 2, ref iid, out store); // GPS_READWRITE
        try {
            var key = new PropertyKey { Format = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), Id = 5 };
            var value = new StringVariant { Type = (ulong)VarEnum.VT_LPWSTR, Value = appId };
            store.SetValue(ref key, ref value);
            store.Commit();
        } finally {
            Marshal.ReleaseComObject(store);
        }
    }
}
'@
}

$bytes = [IO.File]::ReadAllBytes($original)
if ($original -ne $destination) {
    Rename-Item -LiteralPath $original -NewName 'jimaku-studio.lnk'
}
try {
    $link = $shell.CreateShortcut($destination)
    $link.TargetPath = $launcher
    $link.IconLocation = $icon
    $link.Save()
    [JimakuShortcut]::SetAppId($destination, $appId)
    $updated = $shell.CreateShortcut($destination)
    if ($updated.TargetPath -ne $launcher -or $updated.IconLocation -ne $icon -or
        $folder.ParseName('jimaku-studio.lnk').ExtendedProperty('System.AppUserModel.ID') -ne $appId) {
        throw 'Shortcut verification failed.'
    }
} catch {
    [IO.File]::WriteAllBytes($destination, $bytes)
    if ($original -ne $destination) {
        Rename-Item -LiteralPath $destination -NewName ([IO.Path]::GetFileName($original))
    }
    throw
}
Write-Output "Updated: $destination -> $launcher"
