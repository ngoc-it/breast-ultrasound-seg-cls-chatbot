# Workflow 4: Targeted Testing & Bounded Debugging

## Objective
Validate changes with the narrowest relevant test suite, prevent context explosion from massive test outputs, and enforce strict bounds on self-correction loops.

## Step 1: Run Targeted Tests First
Never run the entire test suite on small, localized changes. Locate the unit test file specifically covering the modified component:
- Python: `pytest tests/unit/test_auth.py -k test_login_failure`
- Node: `npm test -- test/auth.test.js`
- Flutter: `flutter test test/auth_test.dart`
- C++: `ctest -R AuthTest`

Execute the command via the test helper to tail output and capture exit codes:
```powershell
powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/run_targeted_test.ps1 -Command "<test-command>" -MaxLines 40
```

## Step 2: Bounded Debug Loop (Max 2 Attempts)
If a test fails, adhere strictly to this loop limit:
- **Attempt 1**: Inspect the failure message and error trace. Locate the exact line using `view_file` (slice). Apply a targeted fix and re-run the targeted test.
- **Attempt 2**: If the test still fails, inspect whether the failure is an environmental issue, a broken test fixture, or a flaw in the original assumption. Apply one more careful correction.
- **Stop Condition**: If the test still fails after Attempt 2:
  - **STOP IMMEDIATELY**.
  - Do not keep guessing or generating random variations.
  - Summarize the failure: command executed, exit code, failure trace, and what was attempted.
  - Ask the user for clarification or guidance.

## Step 3: Run Broader Suite Only When Justified
Run the broader or full test suite only when:
- Public APIs, shared schemas, or core interfaces were modified.
- The user explicitly asks for a full test run.
- Preparing for a final release or pull request.
