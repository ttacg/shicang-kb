$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Write-Host "正在为 Codex 注册拾藏 V5 只读 MCP（personal-collection）..."
& codex mcp add personal-collection -- "$taskRoot\.venv\Scripts\python.exe" -m collectkb.mcp_server
if ($LASTEXITCODE -ne 0) { throw 'Codex MCP registration failed.' }
& codex mcp get personal-collection
