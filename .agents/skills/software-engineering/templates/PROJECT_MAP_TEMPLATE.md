# Project Architecture Map

> Concise reference for agents and developers. Keep under 80 lines. Update incrementally when entry points or build rules change.

## 1. Stack & Runtime
- **Language / Runtime**: [e.g., Python 3.11 / Node.js 20 / Flutter 3 / C++17]
- **Frameworks & Core Libs**: [e.g., Flask, PyTorch, React, CMake]
- **Manifest File(s)**: [e.g., pyproject.toml, package.json, CMakeLists.txt]

## 2. Primary Entry Points
- **Application Core**: [e.g., src/app.py, main.dart, src/index.ts, main.cpp]
- **CLI / Runner**: [e.g., cli.py, bin/run.sh]
- **Configuration**: [e.g., config.yaml, settings.py]

## 3. Directory Layout
- `src/` or `lib/`: Primary source code and business logic
- `tests/`: Unit and integration test suites
- `scripts/`: Local build, validation, and maintenance scripts
- `docs/`: Technical documentation and schemas

## 4. Build, Lint & Test Commands
- **Install / Setup**: [e.g., pip install -e . / npm install]
- **Run Locally**: [e.g., python app.py / npm run dev / flutter run]
- **Targeted Test**: [e.g., pytest tests/test_core.py / npm test -- test/core.spec.js]
- **Full Suite**: [e.g., pytest / npm test / ctest]
- **Format / Lint**: [e.g., ruff check . / eslint .]

## 5. Key Conventions & Invariants
- Code formatting and lint rules enforced.
- Secrets must never be committed; use `.env.example`.
- All tests must pass before merging.
