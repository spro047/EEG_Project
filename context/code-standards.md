# Code Standards

## General

- No enforced linter, no formatter, no type checker. This is a research notebook repo.
- Notebooks mix code, markdown, and saved output — do not strip outputs.
- Python `.py` scripts are standalone and independently runnable.
- Hardcoded paths are the convention (not config files). Change them at the top of each file.
- All warnings are suppressed via `warnings.filterwarnings("ignore")` — do not remove this unless debugging.

## Python

- Use `mne` for EEG I/O and filtering, `scipy` for signal processing, `numpy`/`pandas` for data, `torch` for models.
- Seed all random generators (`random`, `numpy`, `torch`) with `SEED = 42`.
- Use GPU via `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.
- Avoid classes for preprocessing — scripts use functions and a top-level loop.

## Notebooks

- Cell 1: imports + device detection.
- Constants defined in early cells (dataset path, sampling rate, window size).
- Feature extraction functions grouped into their own cell(s).
- Dataset class, model class, training loop in separate cells.
- Use `StratifiedKFold` for CV (but note: current implementation splits windows, not subjects — this is a known issue).
- Save results via `pickle` and model weights via `torch.save`.

## What Not to Do

- Do not add type hints — the codebase does not use them.
- Do not add unit tests — there is no test framework.
- Do not add a `requirements.txt` unless asked — deps are documented in README and AGENTS.md.
- Do not refactor hardcoded paths into configs unless explicitly requested.
