.PHONY: install test download-data

install:
	uv sync --locked

test:
	uv run --locked pytest -q

download-data:
	uv run --locked python -m stager.datasets.download
