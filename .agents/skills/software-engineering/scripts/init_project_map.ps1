<#
.SYNOPSIS
    Generates a bounded PROJECT_MAP.md (< 80 lines) by inspecting manifest files.
.DESCRIPTION
    Safely inspects the workspace directory for manifests across Python, Web, Flutter,
    Embedded/C++, Rust, Go, and Java. Does not overwrite existing PROJECT_MAP.md without -Force.
    Supports non-Git directories gracefully.
.PARAMETER TargetDir
    The root directory of the project to inspect. Defaults to current directory.
.PARAMETER Force
    Explicit switch required to overwrite an existing PROJECT_MAP.md.
#>
[CmdletBinding()]
param (
    [string]$TargetDir = ".",
    [switch]$Force
)

$resolvedDir = Resolve-Path $TargetDir -ErrorAction SilentlyContinue
if (-not $resolvedDir) {
    Write-Error "[ERROR] Target directory '$TargetDir' does not exist."
    exit 1
}

$outputFile = Join-Path $resolvedDir.Path "PROJECT_MAP.md"

if ((Test-Path $outputFile) -and (-not $Force)) {
    Write-Host "[ERROR] PROJECT_MAP.md already exists at '$outputFile'." -ForegroundColor Yellow
    Write-Host "Explicit approval (-Force) is required to overwrite."
    exit 1
}

# Detect Git status safely
$gitStatus = "Standalone directory (Non-Git)"
try {
    $insideGit = & git -C $resolvedDir.Path rev-parse --is-inside-work-tree 2>$null
    if ($LASTEXITCODE -eq 0 -and $insideGit -eq "true") {
        $branch = & git -C $resolvedDir.Path branch --show-current 2>$null
        $gitStatus = "Git repository (Branch: $branch)"
    }
} catch {
    $gitStatus = "Git check skipped / unavailable"
}

# Detect stack and manifests
$detectedStacks = @()
$manifestFiles = @()

$stackSignatures = @{
    "Python / ML / Flask" = @("pyproject.toml", "requirements.txt", "setup.py", "Pipfile", "environment.yml")
    "Node.js / Web"       = @("package.json", "pnpm-lock.yaml", "yarn.lock", "bun.lockb")
    "Flutter / Dart"      = @("pubspec.yaml")
    "C / C++ / Embedded"  = @("CMakeLists.txt", "Makefile", "platformio.ini", "meson.build")
    "Rust"                = @("Cargo.toml")
    "Go"                  = @("go.mod")
    "Java / Kotlin"       = @("pom.xml", "build.gradle", "build.gradle.kts")
}

foreach ($stack in $stackSignatures.Keys) {
    foreach ($file in $stackSignatures[$stack]) {
        $filePath = Join-Path $resolvedDir.Path $file
        if (Test-Path $filePath) {
            $manifestFiles += $file
            if ($detectedStacks -notcontains $stack) {
                $detectedStacks += $stack
            }
        }
    }
}

$stackSummary = if ($detectedStacks.Count -gt 0) { $detectedStacks -join ", " } else { "Generic / Stack manifest not found" }
$manifestSummary = if ($manifestFiles.Count -gt 0) { $manifestFiles -join ", " } else { "None detected" }

# Detect common entry points
$candidateEntries = @(
    "src/app.py", "app.py", "main.py", "src/main.py",
    "src/index.ts", "src/index.js", "index.js", "server.js",
    "lib/main.dart", "src/main.rs", "main.go",
    "src/main.cpp", "main.cpp", "src/main.c", "main.c"
)
$foundEntries = @()
foreach ($entry in $candidateEntries) {
    if (Test-Path (Join-Path $resolvedDir.Path $entry)) {
        $foundEntries += $entry
    }
}
$entrySummary = if ($foundEntries.Count -gt 0) { $foundEntries -join ", " } else { "Review source folder for entry point" }

# Generate bounded map
$content = @"
# Project Architecture Map

> Concise project reference (< 80 lines). Update incrementally when architecture or commands change.

## 1. Stack & Environment
- **Detected Stack**: $stackSummary
- **Manifest Files**: $manifestSummary
- **VCS Status**: $gitStatus

## 2. Key Entry Points
- **Entry Points**: $entrySummary

## 3. Directory Layout
- Review top-level folders and maintain responsibilities here.

## 4. Build, Lint & Test Commands
- **Install Dependencies**: [Inspect manifest to set command, e.g., pip install -r requirements.txt / npm install]
- **Run Application**: [e.g., python main.py / npm run start]
- **Targeted Test**: [e.g., pytest tests/test_core.py / npm test -- test/core.test.js]
- **Full Test Suite**: [e.g., pytest / npm test / ctest]
- **Lint / Format**: [e.g., ruff check . / eslint .]

## 5. Active Conventions
- Keep changes minimal and isolated.
- Run targeted tests before reporting completion.
- Never commit credentials or modify .env files.
"@

Set-Content -Path $outputFile -Value $content -Encoding UTF8
Write-Host "[SUCCESS] Generated PROJECT_MAP.md at '$outputFile'." -ForegroundColor Green
exit 0
