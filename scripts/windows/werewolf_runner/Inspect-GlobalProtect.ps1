<#
.SYNOPSIS
  Shows what Windows' UI Automation sees in GlobalProtect, so the runner's VPN clicks can be fixed.
  Nothing is clicked or typed, and .env is not read.

    powershell -ExecutionPolicy Bypass -File .\Inspect-GlobalProtect.ps1          # dump + screenshot
    powershell -ExecutionPolicy Bypass -File .\Inspect-GlobalProtect.ps1 -Hover   # what's under the mouse

.DESCRIPTION
  First open the GlobalProtect panel (bottom right) while it is NOT connected, so the Connect
  button shows.

  Default: writes logs\<time>_gp_inspect.txt with every element of GlobalProtect's windows (type,
  name, id, class, position), and a screenshot logs\<time>_gp_inspect.png. It also lists every
  element whose name contains "connect".

  -Hover: for -Seconds (default 30), once a second, prints the element under the mouse pointer
  and the pointer's position inside its window. Hold the mouse over the Connect button.
#>
param([switch]$Hover, [int]$Seconds = 30)

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $Here "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, WindowsBase, System.Windows.Forms, System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class WRInspect {
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[void][WRInspect]::SetProcessDPIAware()
$AE = [System.Windows.Automation.AutomationElement]
$TS = [System.Windows.Automation.TreeScope]
$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"

function Describe($El) {
    $c = $El.Current
    $r = $c.BoundingRectangle
    $proc = "?"
    try { $proc = [System.Diagnostics.Process]::GetProcessById($c.ProcessId).ProcessName } catch {}
    return ("{0} name='{1}' id='{2}' class='{3}' rect={4:0},{5:0} {6:0}x{7:0} offscreen={8} enabled={9} process={10}" -f
        $c.ControlType.ProgrammaticName, $c.Name, $c.AutomationId, $c.ClassName, $r.X, $r.Y, $r.Width, $r.Height,
        $c.IsOffscreen, $c.IsEnabled, $proc)
}

function Get-GpWindows {
    $ids = @(Get-Process -Name "PanGPA" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    $found = @()
    foreach ($w in $AE::RootElement.FindAll($TS::Children, [System.Windows.Automation.Condition]::TrueCondition)) {
        try {
            if ($ids -contains $w.Current.ProcessId -or $w.Current.Name -match "(?i)globalprotect|palo alto") { $found += $w }
        } catch {}
    }
    return $found
}

function Add-UiNode($Walker, $El, [int]$Depth, $Lines) {
    if ($Depth -gt 25 -or $Lines.Count -gt 4000) { return }
    try { $Lines.Add((" " * (2 * $Depth)) + (Describe $El)) } catch { $Lines.Add((" " * (2 * $Depth)) + "(unreadable element)") }
    try { $child = $Walker.GetFirstChild($El) } catch { $child = $null }
    while ($null -ne $child) {
        Add-UiNode $Walker $child ($Depth + 1) $Lines
        try { $child = $Walker.GetNextSibling($child) } catch { $child = $null }
    }
}

function Get-TopWindow($El) {
    $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
    $cur = $El
    for ($i = 0; $i -lt 50; $i++) {
        $parent = $walker.GetParent($cur)
        if ($null -eq $parent -or [System.Windows.Automation.Automation]::Compare($parent, $AE::RootElement)) { return $cur }
        $cur = $parent
    }
    return $cur
}

if ($Hover) {
    Write-Host "For $Seconds s: hold the mouse over GlobalProtect's Connect button (Ctrl+C stops)."
    $end = (Get-Date).AddSeconds($Seconds)
    $lines = New-Object System.Collections.Generic.List[string]
    while ((Get-Date) -lt $end) {
        $p = [System.Windows.Forms.Cursor]::Position
        try {
            $el = $AE::FromPoint((New-Object System.Windows.Point($p.X, $p.Y)))
            $win = Get-TopWindow $el
            $wr = $win.Current.BoundingRectangle
            $fx = if ($wr.Width -gt 0) { ($p.X - $wr.X) / $wr.Width } else { 0 }
            $fy = if ($wr.Height -gt 0) { ($p.Y - $wr.Y) / $wr.Height } else { 0 }
            $line = ("mouse {0},{1} | element: {2} | window '{3}' at {4:0},{5:0} {6:0}x{7:0}, mouse at {8:0} px,{9:0} px inside ({10:P0} across, {11:P0} down)" -f
                $p.X, $p.Y, (Describe $el), $win.Current.Name, $wr.X, $wr.Y, $wr.Width, $wr.Height,
                ($p.X - $wr.X), ($p.Y - $wr.Y), $fx, $fy)
        } catch { $line = "mouse $($p.X),$($p.Y) | (no element: $_)" }
        Write-Host $line
        $lines.Add($line)
        Start-Sleep -Seconds 1
    }
    $path = Join-Path $LogDir "${Stamp}_gp_hover.txt"
    Set-Content -LiteralPath $path -Value $lines
    Write-Host "Saved: $path"
    exit 0
}

$lines = New-Object System.Collections.Generic.List[string]
$wins = @(Get-GpWindows)
$lines.Add(("{0} GlobalProtect window(s); PanGPA process ids: {1}" -f $wins.Count,
    ((@(Get-Process -Name "PanGPA" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })) -join ", ")))
$walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
foreach ($w in $wins) { $lines.Add(""); Add-UiNode $walker $w 0 $lines }
$lines.Add("")
$lines.Add("Elements whose name contains 'connect':")
foreach ($w in $wins) {
    foreach ($e in $w.FindAll($TS::Descendants, [System.Windows.Automation.Condition]::TrueCondition)) {
        try { if ($e.Current.Name -match "(?i)connect") { $lines.Add("  " + (Describe $e)) } } catch {}
    }
}
$path = Join-Path $LogDir "${Stamp}_gp_inspect.txt"
Set-Content -LiteralPath $path -Value $lines
$lines | Select-Object -Last 12 | ForEach-Object { Write-Host $_ }

$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
$shot = Join-Path $LogDir "${Stamp}_gp_inspect.png"
$bmp.Save($shot, [System.Drawing.Imaging.ImageFormat]::Png)
$g.Dispose(); $bmp.Dispose()
Write-Host "Saved: $path"
Write-Host "Saved: $shot"
