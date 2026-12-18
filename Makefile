# Paper-to-Code Makefile
# Usage: make <target>
# Common targets: install, install-torch, lint, test, smoke, bench, new

.PHONY: help install install-torch install-all lint format type-check test test-unit test-integration smoke bench new clean

# Default target
help:
	@echo "Paper-to-Code Development Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install        Install core dependencies (classic ML)"
	@echo "  make install-torch  Install core + PyTorch"
	@echo "  make install-all    Install all optional dependencies"
	@echo ""
	@echo "Code Quality:"
	@echo "  make lint           Run ruff + black --check"
	@echo "  make format         Auto-fix with ruff + black"
	@echo "  make type-check     Run mypy"
	@echo "  make pre-commit     Install and run pre-commit hooks"
	@echo ""
	@echo "Testing:"
	@echo "  make test           Run unit tests (pytest)"
	@echo "  make test-unit      Run unit tests only"
	@echo "  make test-integration Run integration tests"
	@echo "  make smoke          Run smoke tests for all papers (CPU)"
	@echo ""
	@echo "Benchmarks:"
	@echo "  make bench          Run benchmarks (requires GPU)"
	@echo "  make bench-smoke    Run smoke benchmarks (CPU only)"
	@echo ""
	@echo "Development:"
	@echo "  make new FIELD=03_cnn SLUG=resnet TITLE=\"ResNet\" YEAR=2015  Scaffold new paper"
	@echo "  make clean          Remove build artifacts and caches"
	@echo ""

# Installation
install:
	pip install -e ".[classic,dev]"

install-torch:
	pip install -e ".[classic,torch,dev]"

install-all:
	pip install -e ".[classic,torch,llm,gnn,rl,generative,benchmark,dev,docs]"

# Code Quality
lint:
	ruff check .
	black --check .

format:
	ruff check --fix .
	black .

type-check:
	mypy paper_implementations scripts tests

pre-commit:
	pre-commit install
	pre-commit run --all-files

# Testing
test:
	pytest tests/unit -q --tb=short

test-unit:
	pytest tests/unit -q --tb=short

test-integration:
	pytest tests/integration -q --tb=short

# Smoke tests - run on CPU, fast
smoke:
	python scripts/smoke_test_all.py --tier cpu

# Benchmarks
bench:
	python scripts/run_benchmarks.py --all --write-md docs/BENCHMARKS.md

bench-smoke:
	python scripts/run_benchmarks.py --all --tier t0 --write-md docs/BENCHMARKS.md

# Scaffolding
# Usage: make new FIELD=03_cnn SLUG=resnet TITLE="Deep Residual Learning" YEAR=2015
new:
	@if [ -z "$(FIELD)" ] || [ -z "$(SLUG)" ] || [ -z "$(TITLE)" ] || [ -z "$(YEAR)" ]; then \
		echo "Usage: make new FIELD=<field> SLUG=<slug> TITLE=\"<title>\" YEAR=<year>"; \
		echo "Example: make new FIELD=03_cnn SLUG=resnet TITLE=\"Deep Residual Learning for Image Recognition\" YEAR=2015"; \
		exit 1; \
	fi
	python scripts/new_paper.py --field $(FIELD) --slug $(SLUG) --title "$(TITLE)" --year $(YEAR)

# Clean
clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".mypy_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	rm -rf build/ dist/ htmlcov/ .coverage
	rm -rf wandb/ runs/ lightning_logs/ tensorboard/

# CI simulation
ci: lint type-check test-unit smoke
	@echo "CI pipeline completed successfully"