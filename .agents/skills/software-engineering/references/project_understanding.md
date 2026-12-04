# Workflow 1: Project Understanding & Architecture Mapping

## Objective
Establish an accurate understanding of the project's architecture, dependencies, and test commands with minimal token consumption.

## Principles
1. **Never Rescan the Entire Workspace**: If `PROJECT_MAP.md` exists, read it first. It provides the stack, entry points, and test commands in fewer than 80 lines.
2. **Deterministic Profiling**: When `PROJECT_MAP.md` is missing, run the deterministic initialization script:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/init_project_map.ps1 -TargetDir .
   ```
   *Note: This script will not overwrite an existing `PROJECT_MAP.md` unless `-Force` is supplied.*
3. **Inspect Only Manifest Files**:
   Do not read directory trees recursively. Check top-level files to identify the stack:
   - **Python / AI / ML**: `pyproject.toml`, `requirements.txt`, `setup.py`
   - **Node / Web**: `package.json`
   - **Flutter / Dart**: `pubspec.yaml`
   - **C / C++ / Embedded**: `CMakeLists.txt`, `Makefile`, `platformio.ini`
   - **Rust**: `Cargo.toml`
   - **Go**: `go.mod`
4. **Identify Entry Points**: View only the first 30–50 lines of detected entry files (e.g., `main.py`, `app.py`, `index.ts`, `lib/main.dart`) to identify routing and initialization.
5. **Incremental Maintenance**: If you add a new module, dependency, or test command during a task, update `PROJECT_MAP.md` incrementally. Do not rewrite it from scratch.
