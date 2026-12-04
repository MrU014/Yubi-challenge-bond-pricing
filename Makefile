PY      ?= python3
VENV    := .venv
BIN     := $(VENV)/bin
STAMP   := $(VENV)/.installed

.PHONY: run test bench sample docker clean

# One command: build env, price the sample data, audit invariants, write out/report.json
run: $(STAMP)
	PYTHONPATH=src PYTHONHASHSEED=0 $(BIN)/python -m yubi_bond demo --data data/sample/market.json --out out

$(STAMP): requirements.txt requirements-dev.txt
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --quiet --disable-pip-version-check -r requirements-dev.txt
	touch $(STAMP)

test: $(STAMP)
	PYTHONHASHSEED=0 $(BIN)/python -m pytest

bench: $(STAMP)
	$(BIN)/python scripts/benchmark.py

sample: $(STAMP)
	$(BIN)/python scripts/gen_sample_data.py

docker:
	docker build -t yubi-bond . && docker run --rm yubi-bond

clean:
	rm -rf $(VENV) out .pytest_cache .hypothesis
