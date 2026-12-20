# Execute every notebook in place (outputs saved), then render each to docs/<name>.html.
# docs/index.html is the hand-written project outline and is not generated.

PYTHON   ?= .venv/bin/python
NBCONVERT = $(PYTHON) -m jupyter nbconvert
TIMEOUT  ?= 1800

NOTEBOOKS := $(wildcard notebooks/*.ipynb)
HTML      := $(patsubst notebooks/%.ipynb,docs/%.html,$(NOTEBOOKS))

.PHONY: all docs clean-docs python-control-tests

all: docs

docs: $(HTML)


# Execute in place so the notebook on disk carries its outputs, then render without re-running.
docs/%.html: notebooks/%.ipynb
	@mkdir -p docs
	$(NBCONVERT) --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=$(TIMEOUT) $<
	$(NBCONVERT) --to html --output-dir docs $<

# Time python-control's own test suite under pure python-control and under control-rs.
python-control-tests: docs/python-control-tests.html

docs/python-control-tests.html: scripts/python_control_tests.py
	$(PYTHON) scripts/python_control_tests.py --out $@

clean-docs:
	rm -f $(HTML)
