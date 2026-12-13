.PHONY: help install test lint check

help:
    @echo "Harbourline Medical Transfers - Available Commands"
    @echo ""
    @echo "  make help     Show available commands"
    @echo "  make install  Install locked dependencies"
    @echo "  make test     Run pytest"
    @echo "  make lint     Run Ruff checks"
    @echo "  make check    Run tests and lint"

install:
    uv sync --locked

test:
    uv run --locked pytest

lint:
    uv run --locked ruff check .

check: lint test
