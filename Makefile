# Shortcuts for the core-satellite-portfolio demo.
# Run `make help` to list them. Every target runs inside the coresat-demo
# conda env through `conda run`, so you don't need to activate it first.

ENV_NAME   := coresat-demo
CONDA      ?= conda
RUN        := $(CONDA) run --no-capture-output -n $(ENV_NAME)
NOTEBOOKS  := $(sort $(wildcard notebooks/*.ipynb))
OUT_DIR    := outputs/notebooks
START_DATE ?= 2018-01-01
END_DATE   ?= 2024-12-31

.DEFAULT_GOAL := help
.PHONY: help env env-remove kernel lab run test test-notebooks lint hooks data lock

help:  ## List the available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-15s %s\n", $$1, $$2}'

env:  ## Create the coresat-demo env (or update it), install src/coresat, register the Jupyter kernel
	@if $(CONDA) env list | awk '{print $$1}' | grep -qx '$(ENV_NAME)'; then \
		echo ">> Updating existing env $(ENV_NAME)"; \
		$(CONDA) env update -n $(ENV_NAME) -f environment.yml --prune; \
	else \
		echo ">> Creating env $(ENV_NAME)"; \
		$(CONDA) env create -f environment.yml; \
	fi
	$(RUN) python -m pip install --no-deps -e .
	$(MAKE) kernel
	@echo ">> Done. Activate with: conda activate $(ENV_NAME)"

env-remove:  ## Delete the coresat-demo env only (no other env is touched)
	$(CONDA) env remove -n $(ENV_NAME) --yes

kernel:  ## Register the env as a Jupyter kernel named "Python (coresat-demo)"
	$(RUN) python -m ipykernel install --user --name $(ENV_NAME) --display-name "Python ($(ENV_NAME))"

lab:  ## Open JupyterLab in the env
	$(RUN) jupyter lab

run:  ## Run every notebook headless with papermill (outputs go to outputs/notebooks/)
	@if [ -z "$(NOTEBOOKS)" ]; then echo ">> No notebooks yet (they arrive in phase 2)."; exit 0; fi
	@mkdir -p $(OUT_DIR)
	@for nb in $(NOTEBOOKS); do \
		echo ">> $$nb"; \
		$(RUN) papermill "$$nb" "$(OUT_DIR)/$$(basename $$nb)" \
			-p start_date $(START_DATE) -p end_date $(END_DATE) || exit 1; \
	done

test:  ## Run the tests in tests/
	$(RUN) pytest

test-notebooks:  ## Execute every notebook top to bottom (fails on the first error)
	$(RUN) pytest --nbmake notebooks/

lint:  ## Run the pre-commit checks (ruff, nbstripout, file hygiene) on every file
	$(RUN) pre-commit run --all-files

hooks:  ## Install the pre-commit git hook in this clone, so the checks run on every commit
	$(RUN) pre-commit install

data:  ## Re-download the sample snapshot (not needed: it is already committed)
	$(RUN) python scripts/build_sample_data.py

lock:  ## Freeze the exact solve for macOS (Apple silicon) and Linux into conda-lock.yml
	@command -v conda-lock >/dev/null 2>&1 || { \
		echo "conda-lock is not installed. Install it once with: pipx install conda-lock"; exit 1; }
	conda-lock lock -f environment.yml -p osx-arm64 -p linux-64 --lockfile conda-lock.yml
