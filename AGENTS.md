# Antigravity Workspace Rules: Token-Efficient Software Engineering

These rules apply to all coding, debugging, testing, and maintenance tasks within this workspace. They are unconditionally active.

## 1. Stack Agnostic & Context-First
- **Inspect Before Changing**: Detect the project's stack, framework, and conventions by inspecting existing manifest files (e.g., `pyproject.toml`, `requirements.txt`, `package.json`, `pubspec.yaml`, `CMakeLists.txt`, `Cargo.toml`). Never assume or hard-code project conventions.
- **Maintain PROJECT_MAP.md**: Use and incrementally update `PROJECT_MAP.md` at the project root (< 80 lines). Do not rescan the entire repository if `PROJECT_MAP.md` already outlines the architecture and entry points.

## 2. Minimal Token Usage
- **Targeted Lookups**: Use `grep_search` to pinpoint symbols, classes, and functions before reading code.
- **Sliced File Views**: Read only relevant line slices (30–80 lines) around target symbols using `view_file` with `StartLine` and `EndLine`. Never read full multi-thousand-line files.
- **Surgical Edits**: Use `replace_file_content` targeting the exact replacement chunk. Avoid full-file rewrites.
- **Single-Agent by Default**: Perform development, debugging, and testing directly in the main agent. Do not spawn subagents unless executing genuinely independent, decoupled explorations.
- **Bounded Correction**: Limit test/build self-correction loops to a maximum of 2 attempts. If an issue is unresolved after 2 attempts, stop, summarize the blocker and test logs, and report to the user.

## 3. Truthful Reporting
- **Verifiable Test Results**: Never report that tests passed unless an actual test command was executed, returned exit code `0`, and produced passing output.
- **Unexecuted Tests**: If tests were not run or none exist, explicitly state: *"Tests were not executed."*
- **No Fabrications**: Never invent APIs, file paths, test results, or token counts. Unmeasured savings must be identified as unverified estimates.

## 4. Scope Control & Safety Boundaries
- **Preserve Unrelated Code**: Never modify lines, comments, or formatting outside the immediate scope of the task. Preserve user work in progress.
- **Approval Gates**: Always request explicit user approval before:
  - Installing or upgrading packages and dependencies.
  - Modifying environment files (`.env`), production configs, or credentials.
  - Deleting files, directories, or resetting Git branches (`git reset --hard`, `git clean`).
  - Running database migrations or destructive queries.
  - Starting long-running daemon processes or expensive workloads.

## 5. Skill Routing & Progressive Disclosure

- **Primary Router:** Use `.agents/skills/software-engineering/SKILL.md` as the default entry point for coding, debugging, planning, testing, and review tasks.
- **Specialist Skills:** Load only the relevant skill from `.agents/skills/` when needed:
  - `incremental-implementation`: staged, minimal implementation.
  - `debugging-and-error-recovery`: root-cause analysis and bounded recovery.
  - `test-driven-development`: test-first implementation where appropriate.
  - `code-review-and-quality`: code review and quality checks.
  - `security-and-hardening`: security-sensitive changes.
  - `performance-optimization`: evidence-driven performance work.
- **No Redundant Instructions:** Do not load every skill or duplicate their full workflows in `AGENTS.md`. Preserve existing references and helper scripts.
- **Conflict Resolution:** Preserve workspace-specific conventions, safety boundaries, approval gates, and the two-attempt debugging limit.
- **Source Preservation:** Treat `external/agent-skills/` as the upstream reference. Do not overwrite existing skills without explicit approval.
