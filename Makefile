# Common tasks. On Windows use Git Bash / WSL, or run the commands directly.
.PHONY: install dev lint format test test-unit test-integration data train-baseline train-blind clean

install:            ## runtime + W&B
	pip install -e ".[wandb]"

dev:                ## everything, plus git hooks
	pip install -e ".[all]"
	pre-commit install

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff check --fix src tests
	ruff format src tests

test:
	pytest

test-unit:
	pytest tests/unit

test-integration:
	pytest tests/integration

data:               ## official dataset (fixed seed and splits)
	tinyvlm-data --out-dir data

train-baseline:
	tinyvlm-train configs/baseline.yaml

train-blind:
	tinyvlm-train configs/blind.yaml

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .coverage htmlcov
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
