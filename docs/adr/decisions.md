# Architecture Decision Records (ADR)

Single-file ADR log. Append new entries at the bottom with the next sequential number.
Keep entries short: **Decision**, **Why**, **Constraint** (rules that follow from it).
Plans in `docs/work/plans/` promote lasting decisions here.

## 001. Atomic Writes for Local Data in `data/`

- **Decision:** All file writes go to a `.tmp` file first and are then renamed to the target path; local data lives in `data/` (gitignored except `.gitkeep`).
- **Why:** Prevents corrupted/half-written files on crashes; keeps `data/` out of git while remaining a simple local store.
- **Constraint:** Always use `pathlib.Path` and the write-tmp-then-rename pattern — no direct writes to final paths.

## 002. <Decision Title>

- **Decision:** <what was decided>
- **Why:** <motivation>
- **Constraint:** <limitations / rules that follow>
