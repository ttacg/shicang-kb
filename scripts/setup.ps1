$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $taskRoot
New-Item -ItemType Directory -Force -Path "$taskRoot\data\tmp" | Out-Null
$env:TMP = "$taskRoot\data\tmp"
$env:TEMP = $env:TMP
if (-not (Test-Path -LiteralPath "$taskRoot\.venv\Scripts\python.exe")) {
    python -m venv "$taskRoot\.venv"
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11+ is required.' }
}
& "$taskRoot\.venv\Scripts\python.exe" -m pip install --cache-dir "$taskRoot\data\pip-cache" -r "$taskRoot\requirements.lock"
if ($LASTEXITCODE -ne 0) { throw 'Locked dependency installation failed.' }
& "$taskRoot\.venv\Scripts\python.exe" -m pip install --cache-dir "$taskRoot\data\pip-cache" --no-deps -e "$taskRoot"
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Host 'Setup complete. Use login.cmd once, then start.cmd. Search/MCP work without Telegram credentials.'
