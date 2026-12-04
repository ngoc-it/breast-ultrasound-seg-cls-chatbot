# Workflow 3: Feature Development & Bug Fixing

## Objective
Implement features and bug fixes with surgical accuracy, minimal diffs, and zero token waste on unread code.

## 2-Step Symbol Targeting Procedure
Never load entire multi-thousand-line files. Always follow this 2-step procedure:

1. **Step 1: Locate the Symbol**:
   Use `grep_search` to find the exact function, class, or error message:
   ```json
   {
     "Query": "def calculate_loss",
     "SearchPath": "D:/workspace/src",
     "MatchPerLine": true
   }
   ```
2. **Step 2: Read Only the Relevant Slice**:
   Use `view_file` with precise `StartLine` and `EndLine` (30–80 lines around the match):
   ```json
   {
     "AbsolutePath": "D:/workspace/src/model.py",
     "StartLine": 120,
     "EndLine": 175
   }
   ```

## Surgical Code Replacement
- Use `replace_file_content` to swap only the targeted block.
- Verify the exact whitespace and indentation in `TargetContent`.
- Do not reformat unchanged functions or remove existing comments.
- Keep diffs small and reversible.

## Scope Budget Check
Before proceeding to testing, check changed files and lines using the helper script:
```powershell
powershell -ExecutionPolicy Bypass -File .agents/skills/software-engineering/scripts/check_scope_diff.ps1 -TargetDir .
```
If the diff exceeds the expected scope, review changes to remove any accidental edits.
