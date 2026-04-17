# simple-rag cleanup — design spec
Date: 2026-04-16

## Scope
Two files: `simple-rag.sh` and `pdf2txt`. Both stay single-file.

---

## simple-rag.sh

### 1. `--ext` flag
- Syntax: `./simple-rag.sh --ext .rb --ext .go index` (repeatable, before or after subcommand)
- Bare extension accepted: `rb` → `.rb`
- Appends to `EXTS` env var; does not replace
- Parsing: consume `--ext VAL` pairs from `$@` before dispatch

### 2. Chunk cleanup after embed
- In `do_index`, after `llm embed-multi` succeeds: `rm -f "$CHUNK_DB"`
- If embed fails (non-zero exit), file stays for debug/resume
- `reset` still deletes file explicitly (unchanged)

### 3. Default dispatch (no args)
- `./simple-rag.sh` → no subcommand, no query:
  1. Call `check_index` — queries llm_db for embedding count in collection
  2. If 0 or missing: prompt `Index $REPO now? [Y/n]` (default Y)
     - Y → `do_index` → enter chat loop
     - N → exit 0
  3. If index exists → enter chat loop directly
- `./simple-rag.sh "some query"` → unrecognized first arg (not a subcommand):
  - Treat as ask query
  - If no index: prompt `No index found. Index $REPO first? [Y/n]` → Y → `do_index` → `do_ask "$query"` → exit
  - If index: `do_ask "$query"` → exit
- Chat loop: `while IFS= read -rp "> " q; do [[ -z "$q" ]] && break; do_ask "$q"; done`
  - EOF (ctrl-D) also exits cleanly

### 4. DRY helpers
- `check_index()` — returns 0 if collection has >0 embeddings, 1 otherwise
- `confirm()` — `confirm "Prompt [Y/n]"` reads stdin, returns 0 on Y/y/enter, 1 on N/n
- `normalize_ext()` — prepend dot if missing
- Remove duplicated dep-check patterns — single `need_cmd` helper
- `py()` wrapper unchanged (already DRY)

### 5. Dispatch order
```
parse --ext flags from $@
cmd = first non-flag arg (or "")
case cmd in
  index|ask|similar|reset) dispatch
  "")                       default (check index, maybe prompt, chat loop)
  *)                        treat as ask query
esac
```

---

## pdf2txt

### 1. Dep policy
- `pdftotext` — required (hard fail, primary extractor)
- `qpdf` — optional; if missing, skip decrypt step with warning, attempt extraction
- `parallel` — optional; fall through to `xargs -P` then sequential loop
- OCR tools (`ocrmypdf`, `tesseract`, `pdftoppm`) — optional; only fail the OCR step if invoked and missing

### 2. Extraction fallback chain (per file, stop at first non-empty result)
Called via `extract_one FILE`:
1. `pdftotext [-layout] FILE out.txt`
2. `mutool draw -F txt FILE out.txt` (if `mutool` in PATH)
3. `pdf2txt.py [-L] FILE > out.txt` (pdfminer.six, if in PATH)
4. `ocrmypdf --sidecar out.txt ... FILE /dev/null` (if `-o` flag and `ocrmypdf` present)
5. `pdftoppm FILE | tesseract stdin out txt` (raw OCR, if `pdftoppm` + `tesseract` present)

Non-empty = `[ -s out.txt ]`. Each step skipped silently if tool missing.

### 3. Parallel strategy
```
if command -v parallel; then
  parallel $JOBS extract_one ::: "${unlocked[@]}"
elif [[ $(nproc 2>/dev/null || sysctl -n hw.logicalcpu) -gt 1 ]]; then
  printf '%s\n' "${unlocked[@]}" | xargs -P "${JOBS:-$(nproc 2>/dev/null || echo 4)}" -I{} bash -c 'extract_one "$@"' _ {}
else
  for f in "${unlocked[@]}"; do extract_one "$f"; done
fi
```
`extract_one` exported via `export -f`.

### 4. qpdf optional decrypt
```
if command -v qpdf; then
  # existing decrypt loop
else
  echo "warn: qpdf not found, skipping decrypt step" >&2
  unlocked=("${pdfs[@]}")
fi
```

---

## Not in scope
- No new files created (both stay single-file)
- No changes to `ask`, `similar`, `reset` behavior
- No changes to env vars or defaults beyond `--ext` appending
- No interactive editor / multiline chat
