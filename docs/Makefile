# Minimal Makefile for Sphinx documentation

SPHINXOPTS    ?=
SPHINXBUILD   ?= sphinx-build
SOURCEDIR     = source
BUILDDIR      = _build

.PHONY: help html clean

help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

html:
	$(SPHINXBUILD) -b html "$(SOURCEDIR)" "$(BUILDDIR)/html" $(SPHINXOPTS) $(O)
	@touch "$(BUILDDIR)/html/.nojekyll"
	@echo ""
	@echo "Build finished. Open $(BUILDDIR)/html/index.html in a browser."

clean:
	rm -rf "$(BUILDDIR)" "$(SOURCEDIR)/generated"
