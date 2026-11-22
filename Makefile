PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
CONFIG ?= configs/arf_immersion.yaml

.PHONY: help venv install test lint calibrate fem all quick clean

help:
	@echo "make venv       create .venv with Python 3.11 and install requirements"
	@echo "make install    install requirements into .venv"
	@echo "make test       run the full pytest suite"
	@echo "make calibrate  calibrate resist thresholds for all patterns"
	@echo "make fem        build the focus-exposure matrices"
	@echo "make all        full reproducible pipeline (run_all.py)"
	@echo "make quick      fast end-to-end smoke pipeline (run_all.py --quick)"

venv:
	python3.11 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

test:
	$(PYTEST) -q

lint:
	$(PYTHON) -m ruff check .

calibrate:
	$(PYTHON) scripts/calibrate_threshold.py --config $(CONFIG)

fem:
	$(PYTHON) scripts/build_fems.py --config $(CONFIG)

all:
	$(PYTHON) scripts/run_all.py --config $(CONFIG)

quick:
	$(PYTHON) scripts/run_all.py --config $(CONFIG) --quick --outdir results_quick --figdir figures_quick

clean:
	rm -rf .pytest_cache .ruff_cache build *.egg-info
