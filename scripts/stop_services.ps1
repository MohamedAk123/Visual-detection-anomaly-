$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$statePath = Join-Path $projectPath 'reports\services\services.json'
if (-not (Test-Path -LiteralPath $statePath)) { Write-Output 'No recorded services.'; exit }
$state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
foreach ($service in $state.services) {
    $running = Get-Process -Id $service.pid -ErrorAction SilentlyContinue
    if ($running -and $running.StartTime.ToUniversalTime().ToString('o') -eq $service.startedUtc) {
        & taskkill.exe /PID $service.pid /T /F | Out-Null
        Write-Output "Stopped $($service.name)"
    }
}
