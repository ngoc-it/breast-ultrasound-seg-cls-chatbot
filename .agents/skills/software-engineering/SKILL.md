---
name: software-engineering
description: >-
  Token-efficient software engineering router across any technology stack (Python, Flask, AI/ML, Web, Flutter, Embedded, C++, Rust). Use when asked to understand architecture, plan features, develop code, fix bugs, run targeted tests, or perform code reviews with minimal token consumption and maximum safety.
---

# Token-Efficient Software Engineering Router

This Skill provides structured, progressive workflows for the complete software engineering lifecycle while minimizing token usage, eliminating redundant repo scans, preventing unlimited debug loops, and maintaining strict safety boundaries.

## Progressive Workflow Routing

Select and read ONLY the specific workflow reference needed for your current task phase:

| Phase | Task Intent | Reference Document |
| :--- | :--- | :--- |
| **1. Architecture & Onboarding** | Explore repo, locate entry points, map stack, initialize or update `PROJECT_MAP.md` | [references/project_understanding.md](./references/project_understanding.md) |
| **2. Scoping & Planning** | Break down feature/bug request into minimal surgical steps without token-heavy specs | [references/requirements_planning.md](./references/requirements_planning.md) |
| **3. Implementation & Bugfix** | Locate symbols via grep, read sliced line ranges, apply targeted chunk replacements | [references/feature_bugfix.md](./references/feature_bugfix.md) |
| **4. Targeted Testing** | Execute isolated test cases, tail outputs, bound debug loops to 2 attempts | [references/targeted_testing.md](./references/targeted_testing.md) |
| **5. Code Review & Verification** | Verify diff scope, check for secret leaks, report exact changed files & test results | [references/code_review_security.md](./references/code_review_security.md) |

## Deterministic PowerShell Helper Scripts

Use these safe local helpers to avoid burning LLM tokens on repetitive shell and text parsing:

- **Initialize Project Map**:
  `powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/init_project_map.ps1 -TargetDir .`
  *(Safe: will not overwrite existing `PROJECT_MAP.md` without `-Force`)*

- **Check Scope and Diff Size**:
  `powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/check_scope_diff.ps1 -TargetDir .`
  *(Safe: non-mutating, handles non-Git workspaces gracefully)*

- **Run Targeted Test with Bounded Output**:
  `powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/run_targeted_test.ps1 -Command "<test-command>" -MaxLines 40`
  *(Safe: captures and returns exact exit code, tails output to prevent context explosion)*

## Core Execution Invariants

1. **Progressive Disclosure**: Do not load multiple reference documents at once. Read only the single reference file relevant to the immediate step.
2. **Single-Agent by Default**: Execute all steps in the main agent context. Subagent spawning is prohibited unless explicitly justified by decoupled, parallel tasks.
3. **Safety Approval Gates**: Request explicit confirmation before package installation, deleting files, modifying production/env configs, or running database migrations.
4. **Bounded Debugging**: After 2 unsuccessful test/build attempts, stop and ask the user for direction rather than looping.
