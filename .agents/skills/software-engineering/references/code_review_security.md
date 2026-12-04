# Workflow 5: Code Review, Security Checks & Truthful Reporting

## Objective
Verify code quality, eliminate security risks, and produce truthful, evidence-backed summaries before completing a task.

## Pre-Commit Verification Checklist

1. **Diff Scope Audit**:
   Run the scope checker to verify modified files:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/check_scope_diff.ps1 -TargetDir .
   ```
   Ensure no temporary files, logs, or unrelated edits are included.

2. **Security & Secret Leak Check**:
   Confirm that none of the following were added to code:
   - Hardcoded API keys, tokens, or private certificates.
   - Database passwords or production URLs.
   - Accidental commits of `.env` or credential files.

3. **Truthful Test Verification**:
   - Only declare tests as passing if you executed them, they exited with code `0`, and you observed passing output.
   - If tests were not run, state clearly: *"Tests were not executed."*
   - Never report synthetic or fabricated test results.

4. **Concise Completion Report**:
   Keep the final response concise and evidence-based:
   - **Summary of Changes**: 2–4 sentences describing what was done.
   - **Exact Files Modified**: Clickable links to every changed file.
   - **Validation Results**: Exact commands run, exit codes, and test status.
   - **Unverified Items**: Any edge cases, integrations, or platforms not tested locally.
