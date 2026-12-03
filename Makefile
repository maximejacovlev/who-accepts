PY ?= ../.venv/bin/python

all:
	$(PY) run_all.py

test:
	$(PY) -m pytest -q tests

report:
	cd src && $(PY) make_docs.py && cd ../report && tectonic -X compile report.tex

.PHONY: all test report
