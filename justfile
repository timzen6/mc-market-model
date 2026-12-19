set dotenv-load := true
set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# Show available commands
default:
    @just --list

# Run pre-commit checks on all files
pc:
    uv run pre-commit run --all-files

# Run CI quality checks (lint, format, type-check)
check:
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy src

# Run tests (e.g. just test -k foo)
test *args:
    uv run pytest {{args}}

# Generate the compact portfolio HTML report
report:
    uv run python explore/portfolio_report.py

# Launch the Streamlit app
app:
    uv run streamlit run src/app/00_Startpage.py
