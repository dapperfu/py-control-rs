# Execute every notebook in place (outputs saved), then render each to docs/<name>.html.
# docs/index.html is the hand-written project outline and is not generated.

PYTHON   ?= .venv/bin/python
NBCONVERT = $(PYTHON) -m jupyter nbconvert
TIMEOUT  ?= 1800

NOTEBOOKS := $(wildcard notebooks/*.ipynb)
HTML      := $(patsubst notebooks/%.ipynb,docs/%.html,$(NOTEBOOKS))

.PHONY: all docs clean-docs

all: docs

docs: $(HTML)


# Execute in place so the notebook on disk carries its outputs, then render without re-running.
docs/%.html: notebooks/%.ipynb | docs
	$(NBCONVERT) --to notebook --execute --inplace \
		--ExecutePreprocessor.timeout=$(TIMEOUT) $<
	$(NBCONVERT) --to html --output-dir docs $<

docs:
	mkdir -p docs

clean-docs:
	rm -f $(HTML)
