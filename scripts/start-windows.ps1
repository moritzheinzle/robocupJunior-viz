<#
.SYNOPSIS
Launch the rcj-sim backend on a Windows Gaming PC using native GPU OpenGL (--gl glfw),
with automatic pull, rebuild, and restart when new commits are merged to origin/master.

.EXAMPLE
.\scripts\start-windows.ps1 -Lan
.\scripts\start-windows.ps1 -Lan -Port 8000 -Build
.\scripts\start-windows.ps1 -Lan -NoAutoUpdate
#>
param(
    [switch]$Lan,
    [int]$Port = 8000,
    [switch]$Build,
    [switch]$NoAutoUpdate,
    [int]$PollSeconds = 30
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Build-WebUi {
    param([bool]$RunCi = $true)
    if (Get-Command npm -ErrorAction SilentlyContinue) {
        Write-Host "Building web UI (web/dist)..."
        if ($RunCi -or -not (Test-Path "web\node_modules")) {
            npm --prefix web ci --no-audit --no-fund
        }
        npm --prefix web run build
    } else {
        Write-Warning "npm not found; skipping web UI build."
    }
}

function Can-AutoUpdate {
    if ($NoAutoUpdate) { return $false }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { return $false }
    $branch = (& git rev-parse --abbrev-ref HEAD 2>$null)
    if ($LASTEXITCODE -ne 0 -or $branch.Trim() -ne "master") { return $false }
    $dirty = (& git status --porcelain 2>$null)
    if ($dirty) { return $false }
    return $true
}

function Sync-RepoUpdate {
    <#
    .SYNOPSIS
    Check origin/master; if ahead, pull, rebuild deps/web as needed, and return
    'script-updated' | 'updated' | 'none'.
    #>
    if (-not (Can-AutoUpdate)) { return "none" }
    & git fetch origin master --quiet 2>$null
    if ($LASTEXITCODE -ne 0) { return "none" }

    $localSha = (& git rev-parse HEAD).Trim()
    $remoteSha = (& git rev-parse origin/master).Trim()
    if ($localSha -eq $remoteSha) { return "none" }

    $changed = & git diff --name-only "$localSha..$remoteSha"
    Write-Host ""
    Write-Host "[auto-update] New version on origin/master ($($localSha.Substring(0,7)) -> $($remoteSha.Substring(0,7))). Pulling..." -ForegroundColor Cyan
    & git pull --ff-only origin master
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "[auto-update] git pull --ff-only failed; keeping current version."
        return "none"
    }

    if ($changed -match "^(pyproject\.toml|uv\.lock)$") {
        Write-Host "[auto-update] Python dependencies changed; running uv sync..." -ForegroundColor Cyan
        uv sync
    }
    if ($changed -match "^web/") {
        $runCi = [bool]($changed -match "^web/package(-lock)?\.json$")
        Build-WebUi -RunCi:$runCi
    }
    if ($changed -match "^scripts/start-windows\.ps1$") {
        return "script-updated"
    }
    return "updated"
}

# Initial update check & build
$initStatus = Sync-RepoUpdate
if ($initStatus -eq "script-updated") {
    Write-Host "[auto-update] start-windows.ps1 was updated; relaunching..." -ForegroundColor Cyan
    & $PSCommandPath @PSBoundParameters
    exit $LASTEXITCODE
}

if ($Build -or -not (Test-Path "web\dist\index.html")) {
    Build-WebUi -RunCi:$true
}

$BindHost = if ($Lan) { "0.0.0.0" } else { "127.0.0.1" }
if ($Lan) {
    Write-Host "LAN mode enabled: ensure Windows Firewall allows TCP port $Port."
} else {
    Write-Host "Loopback mode: forward via SSH with: ssh -L ${Port}:127.0.0.1:${Port} <user>@<windows-host>"
}

if ($NoAutoUpdate) {
    Write-Host "Starting rcj-sim backend on http://${BindHost}:${Port} (GL: glfw, auto-update: off)..."
    uv run rcj-sim --no-browser --gl glfw --host $BindHost --port $Port
    exit $LASTEXITCODE
}

$branch = (& git rev-parse --abbrev-ref HEAD 2>$null)
$dirty = (& git status --porcelain 2>$null)
if ($branch -and $branch.Trim() -ne "master") {
    Write-Warning "Auto-update paused (on branch '$($branch.Trim())', not 'master')."
} elseif ($dirty) {
    Write-Warning "Auto-update paused (uncommitted local changes present)."
} else {
    Write-Host "Auto-update enabled: polling origin/master every ${PollSeconds}s."
}

$proc = $null
function Stop-Backend {
    param($Process)
    if ($null -ne $Process -and -not $Process.HasExited) {
        Write-Host "[auto-update] Stopping rcj-sim (PID $($Process.Id))..."
        try {
            & taskkill /PID $Process.Id /T /F 2>$null | Out-Null
        } catch {
            try { Stop-Process -Id $Process.Id -Force -ErrorAction SilentlyContinue } catch {}
        }
        $Process.WaitForExit(5000) | Out-Null
    }
}

try {
    while ($true) {
        Write-Host "Starting rcj-sim backend on http://${BindHost}:${Port} (GL: glfw)..." -ForegroundColor Green
        $proc = Start-Process -FilePath "uv" -ArgumentList @(
            "run", "rcj-sim", "--no-browser", "--gl", "glfw", "--host", $BindHost, "--port", "$Port"
        ) -NoNewWindow -PassThru

        while (-not $proc.HasExited) {
            Start-Sleep -Seconds ([Math]::Max(5, $PollSeconds))
            if ($proc.HasExited) { break }

            $upd = Sync-RepoUpdate
            if ($upd -eq "updated" -or $upd -eq "script-updated") {
                Stop-Backend -Process $proc
                $proc = $null
                if ($upd -eq "script-updated") {
                    Write-Host "[auto-update] start-windows.ps1 was updated; relaunching..." -ForegroundColor Cyan
                    & $PSCommandPath @PSBoundParameters
                    exit $LASTEXITCODE
                }
                break
            }
        }

        if ($null -ne $proc -and $proc.HasExited) {
            $code = $proc.ExitCode
            $proc = $null
            if ($code -eq 0) {
                Write-Host "rcj-sim exited cleanly (code 0)."
                break
            }
            Write-Warning "rcj-sim exited with code $code. Restarting in 3s (Ctrl+C to quit)..."
            Start-Sleep -Seconds 3
        }
    }
} finally {
    Stop-Backend -Process $proc
}
