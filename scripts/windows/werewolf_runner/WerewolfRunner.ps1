<#
.SYNOPSIS
  Keeps the MSOE VPN (GlobalProtect) up and submits each next 24 h job of the Werewolf RL run on
  Rosie, once the previous one has ended. Windows PowerShell 5.1; runs at logon (Scheduled Task,
  see Install-WerewolfRunner.ps1) or by hand:  powershell -ExecutionPolicy Bypass -File WerewolfRunner.ps1

.DESCRIPTION
  Rosie QOS "chain" allows one job at a time. Nothing on Rosie queues or re-submits jobs; this
  script is the automated submitter (the admins know it is automated):

  1. VPN. If Rosie is not reachable, it shuts GlobalProtect down completely (the app PanGPA.exe
     and its service PanGPS.exe), starts it again (GP_SHORTCUT), clicks "Connect", clicks the
     e-mail field of the Microsoft sign-in window, picks the autofilled account below it, types
     VPN_PIN into the PIN prompt and presses Enter, then waits for Rosie. It does the same
     VPN_RESTART_MINUTES (23 h 20 min) after each successful connect, before GlobalProtect's own
     "will deactivate in 30 min" popup. Only an administrator may stop the service, so that part
     is the elevated task WerewolfRunnerStopGP (see Install-WerewolfRunner.ps1).
  2. Rosie. One Posh-SSH session (password from .env), reconnected when it drops. It runs
       scripts/training/werewolf_continuous/next_job.sh RUN_NAME --status
     and, when the run has no job, next_job.sh RUN_NAME (which sends the daily report and submits
     the next job). Checks are CHECK_MIN..CHECK_MAX minutes apart (random, never under 5); for a
     running job it checks right after the job's end time, so the next job goes in within 5 min.

  Logs and screenshots of failed sign-in steps go to LOG_DIR (default .\logs).
  The desktop must stay logged in and unlocked: clicks and keystrokes need it. Once a minute the
  script moves the mouse one pixel and back, so the screen doesn't turn off.
#>

$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path

# --------------------------------------------------------------------------------------------
# Settings (.env next to this script)
# --------------------------------------------------------------------------------------------
function Read-DotEnv([string]$Path) {
    if (-not (Test-Path $Path)) { throw "Missing ${Path} - copy .env.example to .env and fill it in." }
    $cfg = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        $t = $line.Trim()
        if ($t -eq "" -or $t.StartsWith("#")) { continue }
        $i = $t.IndexOf("=")
        if ($i -lt 1) { continue }
        $cfg[$t.Substring(0, $i).Trim()] = $t.Substring($i + 1).Trim()
    }
    return $cfg
}

$Cfg = Read-DotEnv (Join-Path $Here ".env")
function Get-Setting([string]$Key, [string]$Default = "") {
    if ($Cfg.ContainsKey($Key) -and $Cfg[$Key] -ne "") { return $Cfg[$Key] }
    return $Default
}
$RosieHost   = Get-Setting "ROSIE_HOST" "dh-mgmt4.hpc.msoe.edu"
$RosieUser   = Get-Setting "ROSIE_USER"
$RosiePass   = Get-Setting "ROSIE_PASSWORD"
$VpnPin      = Get-Setting "VPN_PIN"
$GpShortcut  = Get-Setting "GP_SHORTCUT" "C:\ProgramData\Microsoft\Windows\Start Menu\Programs\Palo Alto Networks\GlobalProtect\GlobalProtect.lnk"
$RunName     = Get-Setting "RUN_NAME" "run6"
$RemoteRepo  = Get-Setting "REMOTE_REPO" "~/MatrixChat"
$VpnRestartMinutes = [int](Get-Setting "VPN_RESTART_MINUTES" "1400")
$CheckMin    = [math]::Max(5, [int](Get-Setting "CHECK_MIN_MINUTES" "5"))
$CheckMax    = [math]::Max($CheckMin, [int](Get-Setting "CHECK_MAX_MINUTES" "15"))
$LogDir      = Get-Setting "LOG_DIR" (Join-Path $Here "logs")
foreach ($k in "ROSIE_USER", "ROSIE_PASSWORD", "VPN_PIN") {
    if ((Get-Setting $k) -eq "") { throw "$k is empty in .env" }
}
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Log([string]$Msg) {
    $line = "[{0}] {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Msg
    Add-Content -LiteralPath (Join-Path $LogDir ("runner_{0}.log" -f (Get-Date -Format "yyyyMMdd"))) -Value $line
    Write-Host $line
}

# One runner at a time.
$Mutex = New-Object System.Threading.Mutex($false, "Local\WerewolfRunner")
if (-not $Mutex.WaitOne(0)) { Write-Host "Another WerewolfRunner is already running; exiting."; exit 0 }

# --------------------------------------------------------------------------------------------
# Mouse, keyboard, screenshots, UI Automation
# --------------------------------------------------------------------------------------------
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes, System.Windows.Forms, System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class WRNative {
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
    [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint x, uint y, uint d, UIntPtr e);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
}
"@
[void][WRNative]::SetProcessDPIAware()   # screen coordinates in real pixels whatever the scaling
$AE = [System.Windows.Automation.AutomationElement]
$TS = [System.Windows.Automation.TreeScope]
$CT = [System.Windows.Automation.ControlType]

function Click-At([int]$X, [int]$Y) {
    [void][WRNative]::SetCursorPos($X, $Y)
    Start-Sleep -Milliseconds 150
    [WRNative]::mouse_event(0x0002, 0, 0, 0, [UIntPtr]::Zero)   # left down
    [WRNative]::mouse_event(0x0004, 0, 0, 0, [UIntPtr]::Zero)   # left up
}

# Once a minute: move the mouse one pixel and back, so Windows never sees the PC as idle and the
# screen stays on. It has to be a mouse_event move: SetCursorPos alone doesn't count as input.
$Script:LastMouseMove = [datetime]::MinValue
function Keep-ScreenOn {
    if (((Get-Date) - $Script:LastMouseMove).TotalSeconds -lt 55) { return }
    $Script:LastMouseMove = Get-Date
    try {
        $p = [System.Windows.Forms.Cursor]::Position
        [WRNative]::mouse_event(0x0001, 1, 0, 0, [UIntPtr]::Zero)                    # 1 px right
        Start-Sleep -Milliseconds 50
        [WRNative]::mouse_event(0x0001, [uint32]::MaxValue, 0, 0, [UIntPtr]::Zero)   # 1 px left (-1)
        [void][WRNative]::SetCursorPos($p.X, $p.Y)                                   # exactly where it was
    } catch { Write-Log "mouse move failed: $_" }
}

# Sleep, still moving the mouse once a minute.
function Wait-Awake([int]$Seconds) {
    $until = (Get-Date).AddSeconds($Seconds)
    while ($true) {
        Keep-ScreenOn
        $left = ($until - (Get-Date)).TotalSeconds
        if ($left -le 0) { return }
        Start-Sleep -Milliseconds ([int](1000 * [math]::Min(15, $left)) + 1)
    }
}

# False for hidden and minimized elements. A hidden one has the "empty" rectangle (X = infinity,
# width = -infinity), whose centre is NaN; a minimized window sits at -32000,-32000.
function Test-Clickable($El) {
    try { $r = $El.Current.BoundingRectangle } catch { return $false }
    return ((-not $r.IsEmpty) -and $r.Width -gt 0 -and $r.Height -gt 0 -and $r.X -gt -30000 -and $r.Y -gt -30000)
}

function Click-Element($El) {
    if (-not (Test-Clickable $El)) { throw "cannot click '$($El.Current.Name)': it is hidden or minimized" }
    $r = $El.Current.BoundingRectangle
    Click-At ([int]($r.X + $r.Width / 2)) ([int]($r.Y + $r.Height / 2))
}

function Save-Screenshot([string]$Step) {
    try {
        $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
        $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
        $path = Join-Path $LogDir ("{0}_{1}.png" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $Step)
        $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
        $g.Dispose(); $bmp.Dispose()
        Write-Log "screenshot: $path"
    } catch { Write-Log "screenshot failed: $_" }
}

# A visible top-level window whose name matches $Pattern (and not $Exclude), waiting up to $Seconds.
# The "Microsoft Edge" at the end of every Edge title is ignored, or any Edge window would pass for
# the Microsoft sign-in (\W* because Edge puts an invisible character between the two words).
function Wait-Window([string]$Pattern, [int]$Seconds, [string]$Exclude = "^$") {
    $deadline = (Get-Date).AddSeconds($Seconds)
    do {
        $wins = $AE::RootElement.FindAll($TS::Children, [System.Windows.Automation.Condition]::TrueCondition)
        foreach ($w in $wins) {
            try {
                $n = $w.Current.Name -replace '(?i)microsoft\W*edge\W*$', ''
                if ($n -match $Pattern -and $n -notmatch $Exclude -and (Test-Clickable $w)) { return $w }
            } catch {}
        }
        Start-Sleep -Milliseconds 500
    } while ((Get-Date) -lt $deadline)
    return $null
}

# GlobalProtect's own top-level windows: those of the PanGPA process (any title) or titled
# "GlobalProtect...". Visible ones first. The app can own several (some hidden), so the
# Connect search looks in all of them.
function Get-GpWindows {
    $ids = @(Get-Process -Name "PanGPA" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    $found = @()
    foreach ($w in $AE::RootElement.FindAll($TS::Children, [System.Windows.Automation.Condition]::TrueCondition)) {
        try {
            if ($ids -contains $w.Current.ProcessId -or $w.Current.Name -match "^GlobalProtect") { $found += $w }
        } catch {}
    }
    return @($found | Sort-Object {
        try { if ($_.Current.IsOffscreen -or $_.Current.BoundingRectangle.Width -le 0) { 1 } else { 0 } } catch { 1 }
    })
}

# The "Connect" control in any GlobalProtect window, waiting up to $Seconds for the panel to draw.
# Any control type counts (a button first); on-screen matches before off-screen ones.
# Returns @{ Window; Element } or $null.
function Find-GpConnect([int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    do {
        $fallback = $null
        foreach ($w in (Get-GpWindows)) {
            try { $all = $w.FindAll($TS::Descendants, [System.Windows.Automation.Condition]::TrueCondition) } catch { continue }
            $onscreen = $null
            foreach ($e in $all) {
                try {
                    $c = $e.Current
                    if ($c.Name -notmatch '^\s*Connect\s*$') { continue }
                    $visible = (-not $c.IsOffscreen) -and $c.BoundingRectangle.Width -gt 0
                    if ($visible -and $c.ControlType -eq $CT::Button) { return @{ Window = $w; Element = $e } }
                    if ($visible -and $null -eq $onscreen) { $onscreen = $e }
                    if ($null -eq $fallback) { $fallback = @{ Window = $w; Element = $e } }
                } catch {}
            }
            if ($null -ne $onscreen) { return @{ Window = $w; Element = $onscreen } }
        }
        if ($null -ne $fallback -and (Get-Date) -ge $deadline.AddSeconds(-5)) { return $fallback }
        Start-Sleep -Seconds 1
    } while ((Get-Date) -lt $deadline)
    return $fallback
}

# Every element of GlobalProtect's windows (type, name, id, class, position) into LOG_DIR, so a
# failed step shows what Windows sees in the app.
function Add-UiNode($Walker, $El, [int]$Depth, $Lines) {
    if ($Depth -gt 25 -or $Lines.Count -gt 4000) { return }
    try {
        $c = $El.Current
        $r = $c.BoundingRectangle
        $Lines.Add(("{0}{1} name='{2}' id='{3}' class='{4}' rect={5:0},{6:0} {7:0}x{8:0} offscreen={9} enabled={10}" -f
            (" " * (2 * $Depth)), $c.ControlType.ProgrammaticName, $c.Name, $c.AutomationId, $c.ClassName,
            $r.X, $r.Y, $r.Width, $r.Height, $c.IsOffscreen, $c.IsEnabled))
    } catch { $Lines.Add((" " * (2 * $Depth)) + "(unreadable element)") }
    try { $child = $Walker.GetFirstChild($El) } catch { $child = $null }
    while ($null -ne $child) {
        Add-UiNode $Walker $child ($Depth + 1) $Lines
        try { $child = $Walker.GetNextSibling($child) } catch { $child = $null }
    }
}

function Save-UiTree([string]$Step) {
    try {
        $lines = New-Object System.Collections.Generic.List[string]
        $walker = [System.Windows.Automation.TreeWalker]::RawViewWalker
        $wins = @(Get-GpWindows)
        $lines.Add(("{0} GlobalProtect window(s); PanGPA process ids: {1}" -f $wins.Count,
            ((@(Get-Process -Name "PanGPA" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })) -join ", ")))
        foreach ($w in $wins) { $lines.Add(""); Add-UiNode $walker $w 0 $lines }
        $path = Join-Path $LogDir ("{0}_{1}.txt" -f (Get-Date -Format "yyyyMMdd_HHmmss"), $Step)
        Set-Content -LiteralPath $path -Value $lines
        Write-Log "UI tree: $path"
    } catch { Write-Log "UI tree failed: $_" }
}

function Find-Descendant($Parent, $ControlType, [string]$NamePattern = "") {
    if ($null -eq $Parent) { return $null }
    $cond = New-Object System.Windows.Automation.PropertyCondition($AE::ControlTypeProperty, $ControlType)
    foreach ($e in $Parent.FindAll($TS::Descendants, $cond)) {
        try {
            if (($NamePattern -eq "" -or $e.Current.Name -match $NamePattern) -and (Test-Clickable $e)) { return $e }
        } catch {}
    }
    return $null
}

# --------------------------------------------------------------------------------------------
# VPN
# --------------------------------------------------------------------------------------------
function Test-Rosie {
    $c = New-Object System.Net.Sockets.TcpClient
    try {
        $t = $c.BeginConnect($RosieHost, 22, $null, $null)
        if (-not $t.AsyncWaitHandle.WaitOne(4000)) { return $false }
        $c.EndConnect($t)
        return $true
    } catch { return $false } finally { $c.Close() }
}

function Wait-Rosie([int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    do { if (Test-Rosie) { return $true }; Start-Sleep -Seconds 5 } while ((Get-Date) -lt $deadline)
    return $false
}

# End GlobalProtect completely: the app (PanGPA) and its service (PanGPS). The elevated task
# WerewolfRunnerStopGP does it and starts the service again, which the app needs to connect.
function Stop-GlobalProtect {
    $old = @(Get-Process -Name "PanGPS" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
    Get-Process -Name "PanGPA" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
    try { Start-ScheduledTask -TaskName "WerewolfRunnerStopGP" -ErrorAction Stop }
    catch {
        Write-Log "VPN: ended the app only, not the PanGPS service (run Install-WerewolfRunner.ps1 again): $_"
        Start-Sleep -Seconds 10
        return
    }
    # Done once the service runs under a new process id.
    $deadline = (Get-Date).AddSeconds(60)
    do {
        Start-Sleep -Seconds 1
        $new = @(Get-Process -Name "PanGPS" -ErrorAction SilentlyContinue | ForEach-Object { $_.Id })
        if ($new.Count -gt 0 -and @($new | Where-Object { $old -contains $_ }).Count -eq 0) {
            Write-Log "VPN: GlobalProtect fully shut down (app and service); service started fresh"
            Start-Sleep -Seconds 5
            return
        }
    } while ((Get-Date) -lt $deadline)
    Write-Log "VPN: the PanGPS service did not restart within 60 s; trying to connect anyway"
}

function Connect-GlobalProtect {
    Stop-GlobalProtect
    Write-Log "VPN: starting GlobalProtect"
    Start-Process -FilePath $GpShortcut
    $hit = Find-GpConnect 45
    if ($null -eq $hit) {
        if (Test-Rosie) { Write-Log "VPN: already connected"; return $true }
        $wins = @(Get-GpWindows)
        $names = ($wins | ForEach-Object { try { "'" + $_.Current.Name + "'" } catch { "?" } }) -join ", "
        Write-Log ("VPN: no Connect control in {0} GlobalProtect window(s) [{1}]" -f $wins.Count, $names)
        Save-Screenshot "gp_connect"
        Save-UiTree "gp_tree"
        return $false
    }
    try { [void][WRNative]::SetForegroundWindow([IntPtr]$hit.Window.Current.NativeWindowHandle) } catch {}
    $btn = $hit.Element
    $how = "invoked"
    try { $btn.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke() }
    catch { Click-Element $btn; $how = "clicked" }
    Write-Log ("VPN: {0} Connect ({1} in '{2}')" -f $how, $btn.Current.ControlType.ProgrammaticName, $hit.Window.Current.Name)

    # The MSOE / Microsoft sign-in window (middle of the screen).
    $login = Wait-Window "(?i)sign in|login|microsoft|msoe" 20 "^GlobalProtect$"
    if ($null -eq $login -and $how -eq "invoked") {
        # Some apps accept the automation "invoke" without acting on it: click it with the mouse.
        $again = Find-GpConnect 3
        if ($null -ne $again) {
            try { [void][WRNative]::SetForegroundWindow([IntPtr]$again.Window.Current.NativeWindowHandle) } catch {}
            Click-Element $again.Element
            Write-Log "VPN: Connect still showing after invoke; clicked it with the mouse"
        }
    }
    if ($null -eq $login) { $login = Wait-Window "(?i)sign in|login|microsoft|msoe" 70 "^GlobalProtect$" }
    if ($null -eq $login) {
        if (Wait-Rosie 30) { Write-Log "VPN: connected without a sign-in"; return $true }
        Write-Log "VPN: no sign-in window"; Save-Screenshot "signin_window"; return $false
    }
    Write-Log "VPN: sign-in window '$($login.Current.Name)'"
    Start-Sleep -Seconds 3
    if (-not (Test-Clickable $login)) { Write-Log "VPN: the sign-in window went away"; Save-Screenshot "signin_window"; return $false }
    try { [void][WRNative]::SetForegroundWindow([IntPtr]$login.Current.NativeWindowHandle) } catch {}
    $field = Find-Descendant $login $CT::Edit
    if ($null -ne $field) {
        Click-Element $field
        $r = $field.Current.BoundingRectangle
        $ax = [int]($r.X + $r.Width / 2); $ay = [int]($r.Y + $r.Height + 25)
    } else {
        # No accessible field: click where it sits in the centred sign-in window.
        $w = $login.Current.BoundingRectangle
        $ax = [int]($w.X + $w.Width / 2); $ay = [int]($w.Y + $w.Height * 0.42)
        Click-At $ax $ay
        $ay += 40
    }
    Write-Log "VPN: clicked the sign-in field"
    Start-Sleep -Milliseconds 1500
    Click-At $ax $ay                       # the autofill suggestion right below the field
    Write-Log "VPN: clicked the autofill suggestion"

    $pinWin = Wait-Window "(?i)windows security|making sure|pin|passkey" 20
    if ($null -eq $pinWin) {
        # Second try: pick the suggestion with the keyboard.
        try { if ($null -ne $field) { Click-Element $field } else { Click-At $ax ($ay - 40) } } catch {}
        Start-Sleep -Milliseconds 800
        [System.Windows.Forms.SendKeys]::SendWait("{DOWN}{ENTER}")
        $pinWin = Wait-Window "(?i)windows security|making sure|pin|passkey" 20
    }
    if ($null -ne $pinWin) {
        try { [void][WRNative]::SetForegroundWindow([IntPtr]$pinWin.Current.NativeWindowHandle) } catch {}
        $pinBox = Find-Descendant $pinWin $CT::Edit
        if ($null -ne $pinBox) { try { $pinBox.SetFocus() } catch { Click-Element $pinBox } }
    } else {
        Write-Log "VPN: no PIN window found; typing the PIN into the focused window"
        Save-Screenshot "pin_window"
    }
    Start-Sleep -Milliseconds 500
    [System.Windows.Forms.SendKeys]::SendWait($VpnPin)
    [System.Windows.Forms.SendKeys]::SendWait("{ENTER}")
    Write-Log "VPN: entered the PIN"

    if (Wait-Rosie 180) { Write-Log "VPN: connected (Rosie reachable)"; return $true }
    Write-Log "VPN: still no Rosie 3 min after the PIN"
    Save-Screenshot "after_pin"
    return $false
}

$Script:VpnSince = $null      # when the VPN was last (re)connected by this runner
$Script:VpnBackoff = 1

function Ensure-Vpn {
    if (Test-Rosie) {
        if ($null -eq $Script:VpnSince) { $Script:VpnSince = Get-Date; Write-Log "VPN: Rosie reachable" }
        if (((Get-Date) - $Script:VpnSince).TotalMinutes -lt $VpnRestartMinutes) { return $true }
        Write-Log "VPN: restarting GlobalProtect ($VpnRestartMinutes min after the last connect)"
    } elseif (Wait-Rosie 30) { return $true }   # a short network hiccup: leave the VPN alone
    Close-Rosie
    # An error counts as a failed connect, so it also gets a screenshot and the growing wait.
    try { $ok = Connect-GlobalProtect }
    catch { Write-Log "VPN: error: $_"; Save-Screenshot "vpn_error"; $ok = $false }
    if ($ok) { $Script:VpnSince = Get-Date; $Script:VpnBackoff = 1; return $true }
    $wait = [math]::Min(30, 2 * $Script:VpnBackoff)
    Write-Log "VPN: connect failed; trying again in $wait min"
    $Script:VpnBackoff = $wait
    Wait-Awake (60 * $wait)
    return $false
}

# --------------------------------------------------------------------------------------------
# Rosie (Posh-SSH)
# --------------------------------------------------------------------------------------------
if (-not (Get-Module -ListAvailable -Name Posh-SSH)) {
    throw "Posh-SSH is not installed: run  Install-Module Posh-SSH -Scope CurrentUser  (see runthis.md)"
}
Import-Module Posh-SSH
$Cred = New-Object System.Management.Automation.PSCredential($RosieUser, (ConvertTo-SecureString $RosiePass -AsPlainText -Force))
$Script:Ssh = $null

function Close-Rosie {
    if ($null -ne $Script:Ssh) {
        try { Remove-SSHSession -SessionId $Script:Ssh.SessionId | Out-Null } catch {}
        $Script:Ssh = $null
    }
}

function Ensure-Rosie {
    if ($null -ne $Script:Ssh -and $Script:Ssh.Connected) { return }
    Close-Rosie
    Write-Log "SSH: connecting to $RosieUser@$RosieHost"
    $Script:Ssh = New-SSHSession -ComputerName $RosieHost -Credential $Cred -AcceptKey -ConnectionTimeout 30 -KeepAliveInterval 60
}

# Run next_job.sh on Rosie; returns its KEY=VALUE lines as a hashtable.
function Invoke-NextJob([string]$Extra = "") {
    Ensure-Rosie
    $cmd = "cd $RemoteRepo && scripts/training/werewolf_continuous/next_job.sh $RunName $Extra"
    $r = Invoke-SSHCommand -SessionId $Script:Ssh.SessionId -Command $cmd -TimeOut 600
    $out = @{}
    foreach ($line in $r.Output) {
        $i = $line.IndexOf("=")
        if ($i -gt 0) { $out[$line.Substring(0, $i)] = $line.Substring($i + 1) }
    }
    if (-not $out.ContainsKey("STATE")) { $out["STATE"] = "ERROR"; $out["NOTE"] = ($r.Output + $r.Error) -join " | " }
    return $out
}

# --------------------------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------------------------
$Rng = New-Object System.Random
function Next-CheckAfter([double]$MinMinutes, [double]$MaxMinutes) {
    return (Get-Date).AddMinutes($MinMinutes + $Rng.NextDouble() * ($MaxMinutes - $MinMinutes))
}

Write-Log "runner started (run $RunName on $RosieHost; checks every $CheckMin-$CheckMax min)"
$NextCheck = Get-Date
while ($true) {
    try {
        if (-not (Ensure-Vpn)) { continue }
        if ((Get-Date) -ge $NextCheck) {
            $st = Invoke-NextJob "--status"
            $offset = 0
            if ($st.ContainsKey("NOW_EPOCH")) {   # Rosie's clock vs this PC's
                $offset = [double]$st["NOW_EPOCH"] - [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
            }
            switch ($st["STATE"]) {
                "NONE" {
                    Write-Log "Rosie: the run has no job; submitting the next one"
                    $sub = Invoke-NextJob
                    Write-Log ("Rosie: next_job.sh -> " + (($sub.GetEnumerator() | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join " "))
                    $NextCheck = Next-CheckAfter $CheckMin $CheckMax
                }
                "RUNNING" {
                    $NextCheck = Next-CheckAfter $CheckMin $CheckMax
                    if ($st.ContainsKey("END_EPOCH")) {
                        $endLocal = [DateTimeOffset]::FromUnixTimeSeconds([long]([double]$st["END_EPOCH"] - $offset)).LocalDateTime
                        $justAfter = $endLocal.AddSeconds(60)
                        $earliest = (Get-Date).AddMinutes(5)
                        if ($justAfter -lt $NextCheck) { $NextCheck = $justAfter }
                        if ($NextCheck -lt $earliest) { $NextCheck = $earliest }   # never less than 5 min apart
                        Write-Log ("Rosie: job {0} running until {1:HH:mm}; next check {2:HH:mm}" -f $st["JOB"], $endLocal, $NextCheck)
                    }
                }
                "STOPPED" {
                    Write-Log "Rosie: the run is stopped (STOP file); not submitting"
                    $NextCheck = Next-CheckAfter 30 60
                }
                default {
                    Write-Log ("Rosie: state {0} ({1})" -f $st["STATE"], $st["NOTE"])
                    $NextCheck = Next-CheckAfter $CheckMin $CheckMax
                }
            }
        }
    } catch {
        Write-Log "error: $_"
        Close-Rosie
        $NextCheck = Next-CheckAfter $CheckMin $CheckMax
    }
    Wait-Awake 30
}
