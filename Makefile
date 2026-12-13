.PHONY: install test lint check

install:
	uv sync --locked

test:
	uv run pytest

lint:
	uv run ruff check .

check: test lint
