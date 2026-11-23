<#
.SYNOPSIS
Launch the rcj-sim backend on a Windows Gaming PC using native GPU OpenGL (--gl glfw).

.EXAMPLE
.\scripts\start-windows.ps1
.\scripts\start-windows.ps1 -Lan -Port 8000
#>
param(
    [switch]$Lan,
    [int]$Port = 8000,
    [switch]$Build
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

if ($Build -or -not (Test-Path "web\dist\index.html")) {
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "Building web UI (web/dist)..."
        npm --prefix web ci --no-audit --no-fund
        npm --prefix web run build
    } else {
        Write-Warning "npm not found and web/dist/index.html is missing; API-only mode."
    }
}

$BindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
Write-Host "Starting rcj-sim backend on http://${BindHost}:${Port} (GL: glfw)..."
if ($Lan) {
    Write-Host "LAN mode enabled: ensure Windows Firewall allows TCP port $Port."
} else {
    Write-Host "Loopback mode: forward via SSH with: ssh -L ${Port}:127.0.0.1:${Port} <user>@<windows-host>"
}

uv run rcj-sim --no-browser --gl glfw --host $BindHost --port $Port
