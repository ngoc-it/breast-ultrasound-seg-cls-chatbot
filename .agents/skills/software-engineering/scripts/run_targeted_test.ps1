<#
.SYNOPSIS
    Runs a test command safely, bounding output length while preserving exit codes.
.DESCRIPTION
    Executes a test command, prevents context explosion by tailing long outputs,
    and returns the exact exit code of the underlying test process.
    Never swallows error output or suppresses failures.
.PARAMETER Command
    The exact test command string to execute.
.PARAMETER MaxLines
    Maximum number of output lines to display. Defaults to 40.
#>
[CmdletBinding()]
param (
    [Parameter(Mandatory=$true)]
    [string]$Command,
    [int]$MaxLines = 40
)

Write-Host "[EXECUTING TEST] $Command" -ForegroundColor Cyan

# Generate unique per-execution log paths to prevent collisions across concurrent invocations
$testId = [System.Guid]::NewGuid().ToString("N")
$outLog = Join-Path $env:TEMP "agy_test_${testId}_out.log"
$errLog = Join-Path $env:TEMP "agy_test_${testId}_err.log"

$wrappedCommand = "$Command`nif (`$LASTEXITCODE -ne `$null) { exit `$LASTEXITCODE } else { exit 0 }"

$exitCode = 1
try {
    $process = Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile", "-Command", $wrappedCommand -NoNewWindow -Wait -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $exitCode = $process.ExitCode

    $stdout = if (Test-Path $outLog) { Get-Content $outLog } else { @() }
    $stderr = if (Test-Path $errLog) { Get-Content $errLog } else { @() }
} finally {
    Remove-Item $outLog -ErrorAction SilentlyContinue
    Remove-Item $errLog -ErrorAction SilentlyContinue
}

$allLines = @()
if ($stdout) { $allLines += $stdout }
if ($stderr) { $allLines += $stderr }

$totalLines = $allLines.Count

if ($totalLines -gt $MaxLines) {
    Write-Host "[NOTICE] Test output exceeded $MaxLines lines (total: $totalLines lines). Tailing output:`n" -ForegroundColor Yellow
    $startIndex = [Math]::Max(0, $totalLines - $MaxLines)
    $allLines[$startIndex..($totalLines - 1)] | ForEach-Object { Write-Host $_ }
} else {
    $allLines | ForEach-Object { Write-Host $_ }
}

Write-Host "`n----------------------------------------"
if ($exitCode -eq 0) {
    Write-Host "[TEST SUCCESS] Exit code: $exitCode" -ForegroundColor Green
} else {
    Write-Host "[TEST FAILURE] Exit code: $exitCode" -ForegroundColor Red
}

exit $exitCode
