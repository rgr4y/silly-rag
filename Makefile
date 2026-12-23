PREFIX ?= $(HOME)/.local
PYTHON ?= python3
PART ?= patch

.PHONY: install install-bash install-py bump

install: install-bash install-py

install-bash:
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/libexec/silly-rag"
	install -m 755 bash/pdf2txt "$(DESTDIR)$(PREFIX)/libexec/silly-rag/pdf2txt"
	install -m 755 bash/silly-rag.sh "$(DESTDIR)$(PREFIX)/bin/rag"
	@echo "installed Bash CLI: $(DESTDIR)$(PREFIX)/bin/rag"

install-py:
	@echo "installing silly-rag with $$(command -v $(PYTHON))"
	$(PYTHON) -m pip install --upgrade ".[fast]"
	@$(PYTHON) -c 'import sys, silly_rag; print(f"installed silly-rag {silly_rag.__version__} for {sys.executable}")'

# make bump [PART=patch|minor|major] — updates pyproject.toml and __init__.py
bump:
	$(PYTHON) scripts/bump_version.py $(PART)
