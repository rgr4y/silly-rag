PREFIX ?= $(HOME)/.local

.PHONY: install
install:
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/libexec/simple-rag"
	install -m 755 pdf2txt "$(DESTDIR)$(PREFIX)/libexec/simple-rag/pdf2txt"
	install -m 755 simple-rag.sh "$(DESTDIR)$(PREFIX)/bin/rag"
