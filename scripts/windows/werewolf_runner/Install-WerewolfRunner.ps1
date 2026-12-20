<#
.SYNOPSIS
  Registers WerewolfRunner.ps1 as a Scheduled Task that starts when you log on (so it survives
  reboots once you are logged in again) and is restarted if it stops. Run once, as yourself:
    powershell -ExecutionPolicy Bypass -File Install-WerewolfRunner.ps1
  Remove it with:  Unregister-ScheduledTask -TaskName WerewolfRunner -Confirm:$false
#>
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script = Join-Path $Here "WerewolfRunner.ps1"
if (-not (Test-Path (Join-Path $Here ".env"))) { throw "Create .env first (copy .env.example and fill it in)." }

if (-not (Get-Module -ListAvailable -Name Posh-SSH)) {
    Write-Host "Installing Posh-SSH for your user..."
    Install-Module Posh-SSH -Scope CurrentUser -Force
}

$user = "$env:USERDOMAIN\$env:USERNAME"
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
Write-Host "Registered the WerewolfRunner task (starts at logon). Starting it now..."
Start-ScheduledTask -TaskName "WerewolfRunner"
Write-Host "Logs: $(Join-Path $Here 'logs')"
