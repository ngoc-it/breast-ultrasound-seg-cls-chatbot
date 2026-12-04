# Workflow 2: Requirement Analysis & Implementation Planning

## Objective
Formulate a concise, actionable implementation plan without burning tokens on speculative designs or verbose documentation.

## Principles
1. **Scope Bounding**: Break down the user's request into the minimum set of code modifications needed to satisfy requirements.
2. **Avoid Token-Heavy Plans**: Keep the plan under 30 lines. Use this structured format:
   - **Problem / Goal**: 1–2 sentences defining the task.
   - **Impacted Files**: List of exact files to inspect or modify.
   - **Step-by-Step Changes**: Bulleted list of surgical modifications.
   - **Targeted Verification**: Exact test or command to validate the change.
3. **Check Safety Gates Early**:
   If the plan requires any of the following, flag them for user confirmation before starting:
   - Installing external libraries or CLI packages.
   - Modifying `.env` or configuration secrets.
   - Altering database schemas or executing destructive queries.
   - Deleting or renaming existing files.
4. **No Premature Architecture**: Do not propose abstract frameworks, unnecessary classes, or premature generalizations for simple features or bug fixes.
