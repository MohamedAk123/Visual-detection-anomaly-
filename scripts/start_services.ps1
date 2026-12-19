param([int]$WebPort = 3000, [int]$ApiPort = 8000, [int]$MlflowPort = 5000)
$ErrorActionPreference = 'Stop'
$projectPath = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'Create .venv and install requirements-lock.txt first.' }
$appDirectory = Join-Path $projectPath 'app'
$nodePath = (Get-Command node.exe -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath (Join-Path $appDirectory '.next\BUILD_ID'))) { throw 'Build the frontend first: cd app; npm.cmd ci; npm.cmd run build' }
$logDirectory = Join-Path $projectPath 'reports\services'
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$statePath = Join-Path $logDirectory 'services.json'
if (Test-Path -LiteralPath $statePath) {
    $previous = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    foreach ($service in $previous.services) {
        $running = Get-Process -Id $service.pid -ErrorAction SilentlyContinue
        if ($running -and $running.StartTime.ToUniversalTime().ToString('o') -eq $service.startedUtc) {
            throw 'Services already running. Use scripts/stop_services.ps1 first.'
        }
    }
}
foreach ($port in @($WebPort, $ApiPort, $MlflowPort)) {
    $probe = New-Object System.Net.Sockets.TcpClient
    try {
        $probe.Connect('127.0.0.1', $port)
        throw "Port $port is already in use. Choose another port or stop its service."
    } catch [System.Net.Sockets.SocketException] {
        # No listener; this port is available.
    } finally { $probe.Dispose() }
}
$env:MLFLOW_DISABLE_TELEMETRY = 'true'
$env:MLFLOW_DISABLE_AGENT_HINT = '1'
$env:VAD_MLFLOW_URL = "http://127.0.0.1:$MlflowPort"
$env:VAD_API_URL = "http://127.0.0.1:$ApiPort"
$env:NEXT_TELEMETRY_DISABLED = '1'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OPENCV_FOR_THREADS_NUM = '2'
$databasePath = (Join-Path $projectPath 'mlflow.db').Replace('\', '/')
$trackingUri = 'sqlite:///' + $databasePath
$started = @()
try {
    $backend = Start-Process -FilePath $pythonPath -WorkingDirectory $projectPath -WindowStyle Hidden -PassThru -ArgumentList @(
        '-m', 'uvicorn', 'src.api:app', '--host', '127.0.0.1', '--port', "$ApiPort"
    ) -RedirectStandardOutput (Join-Path $logDirectory 'api.out.log') -RedirectStandardError (Join-Path $logDirectory 'api.err.log')
    $started += [pscustomobject]@{name='api'; pid=$backend.Id; startedUtc=$backend.StartTime.ToUniversalTime().ToString('o'); url="http://127.0.0.1:$ApiPort"}
    $ui = Start-Process -FilePath $nodePath -WorkingDirectory $appDirectory -WindowStyle Hidden -PassThru -ArgumentList @(
        'node_modules/next/dist/bin/next', 'start', '--hostname', '127.0.0.1', '--port', "$WebPort"
    ) -RedirectStandardOutput (Join-Path $logDirectory 'web.out.log') -RedirectStandardError (Join-Path $logDirectory 'web.err.log')
    $started += [pscustomobject]@{name='nextjs'; pid=$ui.Id; startedUtc=$ui.StartTime.ToUniversalTime().ToString('o'); url="http://127.0.0.1:$WebPort"}
    $tracking = Start-Process -FilePath $pythonPath -WorkingDirectory $projectPath -WindowStyle Hidden -PassThru -ArgumentList @(
        '-m', 'mlflow', 'ui', '--backend-store-uri', ('"' + $trackingUri + '"'), '--host', '127.0.0.1', '--port', "$MlflowPort"
    ) -RedirectStandardOutput (Join-Path $logDirectory 'mlflow.out.log') -RedirectStandardError (Join-Path $logDirectory 'mlflow.err.log')
    $started += [pscustomobject]@{name='mlflow'; pid=$tracking.Id; startedUtc=$tracking.StartTime.ToUniversalTime().ToString('o'); url="http://127.0.0.1:$MlflowPort"}
    @{services=$started} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $statePath -Encoding UTF8
    $started | Select-Object name,url,pid | Format-Table -AutoSize
} catch {
    foreach ($service in $started) { & taskkill.exe /PID $service.pid /T /F 2>$null | Out-Null }
    throw
}
