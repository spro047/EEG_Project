# AI Workflow Rules

## Approach

This is a local-research EEG analysis project with no CI/CD, no tests, and no deployment pipeline. Work incrementally: understand the existing code, make minimal surgical changes, verify by running the actual scripts/notebooks. Do not add infrastructure (tests, CI, packaging) unless explicitly asked — this is a notebook-first research repo.

## Scoping Rules

- Change one file at a time (one `.py` script or one notebook cell block).
- Prefer editing existing hardcoded paths over adding a config system unless asked.
- Do not refactor code that works — bugfix only.
- Do not create new notebooks unless explicitly requested.

## When to Split Work

Split if a task involves:
- Both preprocessing script changes AND notebook model changes — these are independent domains.
- Both path configuration AND algorithmic logic.
- Adding a new feature AND fixing an existing bug — do these in separate turns.

## Handling Missing Requirements

- If a requirement is ambiguous about model architecture, default to the existing BiLSTM design.
- If unsure about preprocessing parameters, check `preprocess_eeg.py` for the canonical numbers.
- Resolve ambiguities by asking the user with a short list of options.

## Protected Files

Do not modify the following unless explicitly instructed:
- `__MACOSX/` — macOS metadata, not project files
- `venv_eeg/` — broken virtual environment, not salvageable
- `.codegraph/` — tool index, not project code
- Any `.fif`, `.set`, `.edf`, `.fdt` files — binary data files

## Keeping Docs in Sync

Update the relevant context file whenever:
- Preprocessing pipeline stages are added or reordered (`architecture.md`)
- Model architecture changes (`architecture.md`)
- New notebooks or scripts are added (`project-overview.md`)
- Progress advances (`progress-tracker.md`)

## Before Moving to the Next Unit

1. The current change runs without errors (`python script.py` or notebook cell execution)
2. `AGENTS.md` and context files reflect the current state if anything changed
3. Did not leave hardcoded test paths or temporary debugging code behind
