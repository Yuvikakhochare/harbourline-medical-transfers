.PHONY: help install test lint features check

help:
	@echo "Harbourline Medical Transfers - Available Commands"
	@echo "  make install   Install locked dependencies"
	@echo "  make test      Run pytest"
	@echo "  make lint      Run Ruff checks"
	@echo "  make features  Build forecasting features"
	@echo "  make check     Run tests and lint"

install:
	uv sync --locked

test:
	uv run --locked python -m pytest

lint:
	uv run --locked ruff check .

features:
	uv run --locked python -m scripts.build_features

check: lint test
