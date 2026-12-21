<#
.SYNOPSIS
  Registers WerewolfRunner.ps1 as a Scheduled Task that starts when you log on (so it survives
  reboots once you are logged in again) and is restarted if it stops. Run once, as yourself:
    powershell -ExecutionPolicy Bypass -File Install-WerewolfRunner.ps1
  Run it again after updating WerewolfRunner.ps1.

  It also registers WerewolfRunnerStopGP, which the runner starts to shut GlobalProtect down
  completely. Only an administrator may stop the PanGPS service, so that task runs elevated and
  registering it shows one UAC prompt. The runner itself stays non-elevated.

  Remove both with:  Unregister-ScheduledTask -TaskName WerewolfRunner, WerewolfRunnerStopGP
  (from an administrator PowerShell)
#>
param([string]$StopTaskFor = "")   # used by the script itself for the elevated part

$ErrorActionPreference = "Stop"

if ($StopTaskFor -ne "") {
    # Ends the app and the service, then starts the service again. The commands are stored in the
    # task itself, not in a file, so nothing non-elevated can change what runs elevated.
    $stopGp = @'
Get-Process PanGPA -ErrorAction SilentlyContinue | Stop-Process -Force
sc.exe stop PanGPS | Out-Null
for ($i = 0; $i -lt 20 -and (Get-Service PanGPS).Status -ne "Stopped"; $i++) { Start-Sleep -Seconds 1 }
Get-Process PanGPA, PanGPS -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 3
Start-Service PanGPS
'@
    $enc = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($stopGp))
    $action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
        -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -EncodedCommand $enc"
    $principal = New-ScheduledTaskPrincipal -UserId $StopTaskFor -LogonType Interactive -RunLevel Highest
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 2) -MultipleInstances IgnoreNew
    Register-ScheduledTask -TaskName "WerewolfRunnerStopGP" -Action $action -Principal $principal -Settings $settings `
        -Description "Werewolf RL: end GlobalProtect (PanGPA, PanGPS) and start its service again" -Force | Out-Null
    exit 0
}

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script = Join-Path $Here "WerewolfRunner.ps1"
if (-not (Test-Path (Join-Path $Here ".env"))) { throw "Create .env first (copy .env.example and fill it in)." }

if (-not (Get-Module -ListAvailable -Name Posh-SSH)) {
    Write-Host "Installing Posh-SSH for your user..."
    Install-Module Posh-SSH -Scope CurrentUser -Force
}

$user = "$env:USERDOMAIN\$env:USERNAME"

Write-Host "Registering WerewolfRunnerStopGP (accept the administrator prompt)..."
try {
    $p = Start-Process powershell.exe -Verb RunAs -Wait -PassThru -WindowStyle Hidden `
        -ArgumentList "-NoProfile -ExecutionPolicy Bypass -File `"$($MyInvocation.MyCommand.Path)`" -StopTaskFor `"$user`""
    if ($p.ExitCode -ne 0) { throw "exit code $($p.ExitCode)" }
    Get-ScheduledTask -TaskName "WerewolfRunnerStopGP" | Out-Null
} catch {
    Write-Warning "WerewolfRunnerStopGP is not registered ($_). The runner will only end the GlobalProtect app, not its service."
}

$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Script`"" -WorkingDirectory $Here
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
# Interactive: it must click GlobalProtect and the sign-in window on your desktop.
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -StartWhenAvailable -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Days 0) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName "WerewolfRunner" -Action $action -Trigger $trigger -Principal $principal `
    -Settings $settings -Description "Werewolf RL: keep the MSOE VPN up and submit each next Rosie job" -Force | Out-Null
Stop-ScheduledTask -TaskName "WerewolfRunner"   # an older copy may still be running
Write-Host "Registered the WerewolfRunner task (starts at logon). Starting it now..."
Start-ScheduledTask -TaskName "WerewolfRunner"
Write-Host "Logs: $(Join-Path $Here 'logs')"
