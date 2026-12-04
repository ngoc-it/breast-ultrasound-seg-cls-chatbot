<#
.SYNOPSIS
    Inspects git changes and verifies diff scope without modifying any files.
.DESCRIPTION
    Safely inspects changed files and line modifications using Git.
    Handles non-Git folders gracefully without erroring.
    Never executes mutating commands (e.g. reset, checkout, clean).
.PARAMETER TargetDir
    Directory to inspect. Defaults to current directory.
.PARAMETER MaxChangedLines
    Threshold for warning about potentially bloated diffs. Defaults to 150.
#>
[CmdletBinding()]
param (
    [string]$TargetDir = ".",
    [int]$MaxChangedLines = 150
)

$resolvedDir = Resolve-Path $TargetDir -ErrorAction SilentlyContinue
if (-not $resolvedDir) {
    Write-Error "[ERROR] Target directory '$TargetDir' does not exist."
    exit 1
}

# Check if inside a Git work tree
$insideGit = $false
try {
    $check = & git -C $resolvedDir.Path rev-parse --is-inside-work-tree 2>$null
    if ($LASTEXITCODE -eq 0 -and $check -eq "true") {
        $insideGit = $true
    }
} catch {
    $insideGit = $false
}

if (-not $insideGit) {
    Write-Host "[NOTICE] Non-Git workspace detected at '$($resolvedDir.Path)'. Git diff checking skipped." -ForegroundColor Cyan
    exit 0
}

Write-Host "--- Git Status (Changed & Untracked Files) ---" -ForegroundColor Cyan
$status = & git -C $resolvedDir.Path status --porcelain
if ([string]::IsNullOrWhiteSpace($status)) {
    Write-Host "Working tree clean. No modified or untracked files."
    exit 0
}
Write-Host $status

Write-Host "`n--- Git Diff Stat ---" -ForegroundColor Cyan
$diffStat = & git -C $resolvedDir.Path diff --stat
if (-not [string]::IsNullOrWhiteSpace($diffStat)) {
    Write-Host $diffStat
}

# Parse approximate line changes
$totalLinesChanged = 0
$numStat = & git -C $resolvedDir.Path diff --numstat
if (-not [string]::IsNullOrWhiteSpace($numStat)) {
    foreach ($line in ($numStat -split "`r?`n")) {
        if ($line -match "^\s*(\d+)\s+(\d+)\s+(.+)") {
            $added = [int]$matches[1]
            $deleted = [int]$matches[2]
            $totalLinesChanged += ($added + $deleted)
        }
    }
}

Write-Host "`n[SUMMARY] Total modified lines: $totalLinesChanged" -ForegroundColor Green
if ($totalLinesChanged -gt $MaxChangedLines) {
    Write-Host "[WARNING] Modified lines ($totalLinesChanged) exceed target scope budget ($MaxChangedLines lines)." -ForegroundColor Yellow
    Write-Host "Review changed lines to ensure unrelated edits or reformatting are eliminated."
}

exit 0
