PREFIX ?= $(HOME)/.local

.PHONY: install
install:
	install -d "$(DESTDIR)$(PREFIX)/bin" "$(DESTDIR)$(PREFIX)/libexec/silly-rag"
	install -m 755 bash/pdf2txt "$(DESTDIR)$(PREFIX)/libexec/silly-rag/pdf2txt"
	install -m 755 bash/silly-rag.sh "$(DESTDIR)$(PREFIX)/bin/rag"
