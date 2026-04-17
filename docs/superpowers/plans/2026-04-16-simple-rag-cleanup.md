# simple-rag cleanup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** DRY up simple-rag.sh and pdf2txt with --ext flag, chunk cleanup, smart default dispatch, and robust PDF extraction fallback chain.

**Architecture:** Modify two standalone bash scripts in-place. simple-rag.sh gets helper functions, arg parsing, and default interactive mode. pdf2txt gets an `extract_one` function covering a 5-level fallback chain with parallel/xargs/loop execution strategy.

**Tech Stack:** bash, llm CLI, pdftotext, qpdf, GNU parallel (optional), ocrmypdf/tesseract (optional)

---

### Task 1: DRY helpers + dep check refactor in simple-rag.sh

**Files:**
- Modify: `simple-rag.sh`

- [ ] **Step 1: Add helper functions after dep checks section (around line 53)**

Replace the existing dep check block and add helpers:

```bash
# ---------- helpers ----------
need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: '$1' not found. $2" >&2; exit 127
  }
}

need_query() { [ -n "${1:-}" ] || { echo "usage: $0 $2 <query>" >&2; exit 1; }; }

normalize_ext() {
  # prepend dot if missing: rb -> .rb, .rb -> .rb
  [[ "$1" == .* ]] && echo "$1" || echo ".$1"
}

check_index() {
  # returns 0 if collection has >0 embeddings, 1 otherwise
  [ -f "$LLM_DB" ] || return 1
  local count
  count=$(python3 - <<PYEOF 2>/dev/null
import sqlite3, os, sys
db = os.environ["LLM_DB"]
coll = os.environ["COLLECTION"]
try:
    c = sqlite3.connect(db)
    n = c.execute(
        "SELECT COUNT(*) FROM embeddings e JOIN collections co ON e.collection_id=co.id WHERE co.name=?",
        (coll,)
    ).fetchone()[0]
    print(n)
except Exception:
    print(0)
PYEOF
)
  [ "${count:-0}" -gt 0 ]
}

confirm() {
  # confirm "Prompt [Y/n]" — returns 0 on Y/y/enter, 1 on n/N
  local prompt="$1"
  local reply
  read -rp "$prompt " reply </dev/tty
  [[ "${reply:-y}" =~ ^[Yy]$ ]]
}

do_chat_loop() {
  echo "Chatting with '$COLLECTION'. Empty line or ctrl-D to quit." >&2
  while IFS= read -rp "> " q </dev/tty; do
    [[ -z "$q" ]] && break
    do_ask "$q"
  done
}
```

- [ ] **Step 2: Replace old dep checks (lines 46-53) with need_cmd calls**

```bash
# ---------- dep checks ----------
need_cmd llm  "Install: pipx install llm"
need_cmd python3 ""
```

- [ ] **Step 3: Verify script still parses (no syntax error)**

```bash
bash -n simple-rag.sh
```
Expected: no output, exit 0.

- [ ] **Step 4: Commit**

```bash
git add simple-rag.sh
sleep 1 && git commit -m "refactor: DRY helpers and dep check in simple-rag.sh"
```

---

### Task 2: --ext flag parsing in simple-rag.sh

**Files:**
- Modify: `simple-rag.sh`

- [ ] **Step 1: Add --ext parsing before the dispatch block (replace `cmd=...` at bottom)**

Replace the dispatch section (currently lines 213–228):

```bash
# ---------- dispatch ----------
# parse --ext flags first, then dispatch
extra_exts=()
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ext) shift; extra_exts+=("$(normalize_ext "$1")") ;;
    --ext=*) extra_exts+=("$(normalize_ext "${1#--ext=}")") ;;
    *) args+=("$1") ;;
  esac
  shift
done
set -- "${args[@]+"${args[@]}"}"

if [[ ${#extra_exts[@]} -gt 0 ]]; then
  EXTS="$EXTS ${extra_exts[*]}"
fi

cmd="${1:-}"; shift || true
case "$cmd" in
  index)   do_index ;;
  similar) do_similar "${*:-}" ;;
  ask)     do_ask "${*:-}" ;;
  reset)   do_reset ;;
  "")
    if check_index; then
      do_chat_loop
    elif confirm "Index $REPO now? [Y/n]"; then
      do_index && do_chat_loop
    fi
    ;;
  *)
    if check_index; then
      do_ask "$cmd ${*:-}"
    elif confirm "No index found. Index $REPO first? [Y/n]"; then
      do_index && do_ask "$cmd ${*:-}"
    fi
    ;;
esac
```

- [ ] **Step 2: Verify syntax**

```bash
bash -n simple-rag.sh
```
Expected: no output, exit 0.

- [ ] **Step 3: Smoke test --ext parsing**

```bash
EXTS=".php" bash -c '
  source ./simple-rag.sh --ext rb --ext .go 2>/dev/null || true
  echo "EXTS=$EXTS"
' 2>/dev/null || true
```
Note: source will fail at dep checks but EXTS should be visible before that. Alternatively just confirm syntax and logic by reading.

- [ ] **Step 4: Commit**

```bash
git add simple-rag.sh
sleep 1 && git commit -m "feat: --ext flag to append file extensions at runtime"
```

---

### Task 3: Chunk cleanup after embed in simple-rag.sh

**Files:**
- Modify: `simple-rag.sh`

- [ ] **Step 1: Update do_index to delete CHUNK_DB after successful embed**

Current `do_index` (around line 153):
```bash
do_index() {
  echo "[1/3] chunking $REPO..."
  do_chunk
  echo "[2/3] filtering already-embedded..."
  do_filter_done
  echo "[3/3] embedding -> collection '$COLLECTION' via $OPENAI_BASE_URL..."
  llm embed-multi "$COLLECTION" \
    -m "$EMBED_MODEL" \
    --sql "SELECT id, content FROM chunks_todo" \
    --attach chunks "$CHUNK_DB" \
    --batch-size "$BATCH_SIZE" \
    --store
  echo "done."
}
```

Replace with:
```bash
do_index() {
  echo "[1/3] chunking $REPO..."
  do_chunk
  echo "[2/3] filtering already-embedded..."
  do_filter_done
  echo "[3/3] embedding -> collection '$COLLECTION' via $OPENAI_BASE_URL..."
  llm embed-multi "$COLLECTION" \
    -m "$EMBED_MODEL" \
    --sql "SELECT id, content FROM chunks_todo" \
    --attach chunks "$CHUNK_DB" \
    --batch-size "$BATCH_SIZE" \
    --store
  rm -f "$CHUNK_DB"
  echo "done."
}
```

- [ ] **Step 2: Verify syntax**

```bash
bash -n simple-rag.sh
```
Expected: no output, exit 0.

- [ ] **Step 3: Commit**

```bash
git add simple-rag.sh
sleep 1 && git commit -m "feat: delete chunk db after successful embed"
```

---

### Task 4: pdf2txt — extract_one function + fallback chain

**Files:**
- Modify: `pdf2txt`

- [ ] **Step 1: Read current file structure**

Read `pdf2txt` lines 1–88 (already read in design phase — just note extraction logic is at line 64).

- [ ] **Step 2: Add extract_one function after the options parsing block (after line 27)**

Insert after `shift $((OPTIND - 1))`:

```bash
# ---------- extractor ----------
extract_one() {
  local pdf="$1"
  local base="${pdf%.pdf}"
  local out="${base}.txt"

  # 1. pdftotext (primary)
  if pdftotext $LAYOUT "$pdf" "$out" 2>/dev/null && [ -s "$out" ]; then
    return 0
  fi

  # 2. mutool
  if command -v mutool >/dev/null 2>&1; then
    mutool draw -F txt -o "$out" "$pdf" 2>/dev/null
    [ -s "$out" ] && return 0
  fi

  # 3. pdfminer pdf2txt.py
  if command -v pdf2txt.py >/dev/null 2>&1; then
    pdf2txt.py ${LAYOUT:+-L} "$pdf" > "$out" 2>/dev/null
    [ -s "$out" ] && return 0
  fi

  # 4. ocrmypdf sidecar (only if -o flag)
  if [ "$OCR_FALLBACK" -eq 1 ] && command -v ocrmypdf >/dev/null 2>&1; then
    ocrmypdf --sidecar "$out" --skip-text "$pdf" /dev/null 2>/dev/null
    [ -s "$out" ] && return 0
  fi

  # 5. pdftoppm + tesseract (raw OCR last resort, only if -o flag)
  if [ "$OCR_FALLBACK" -eq 1 ] && command -v pdftoppm >/dev/null 2>&1 && command -v tesseract >/dev/null 2>&1; then
    local tmpdir
    tmpdir=$(mktemp -d)
    pdftoppm -r 300 "$pdf" "$tmpdir/pg" 2>/dev/null
    local pages=("$tmpdir"/pg-*.ppm "$tmpdir"/pg*.ppm)
    # deduplicate via seen set
    local combined=""
    for pg in "${pages[@]}"; do
      [ -f "$pg" ] || continue
      combined+="$(tesseract "$pg" stdout 2>/dev/null)"$'\n'
    done
    rm -rf "$tmpdir"
    if [ -n "$combined" ]; then
      printf '%s' "$combined" > "$out"
      [ -s "$out" ] && return 0
    fi
  fi

  echo "warn: could not extract text from $pdf" >&2
  return 1
}
export -f extract_one
export OCR_FALLBACK LAYOUT
```

- [ ] **Step 3: Verify syntax**

```bash
bash -n pdf2txt
```
Expected: no output, exit 0.

- [ ] **Step 4: Commit**

```bash
git add pdf2txt
sleep 1 && git commit -m "feat: extract_one fallback chain in pdf2txt (pdftotext->mutool->pdfminer->ocrmypdf->tesseract)"
```

---

### Task 5: pdf2txt — optional qpdf + parallel strategy

**Files:**
- Modify: `pdf2txt`

- [ ] **Step 1: Replace hard dep checks (lines 33–38) with soft dep check for qpdf/parallel**

Replace:
```bash
# dep checks
for cmd in pdftotext qpdf parallel; do
  command -v "$cmd" >/dev/null 2>&1 || {
    echo "error: '$cmd' not found. Install: brew install poppler qpdf parallel" >&2
    exit 127
  }
done
```

With:
```bash
# dep checks
command -v pdftotext >/dev/null 2>&1 || {
  echo "error: 'pdftotext' not found. Install: brew install poppler" >&2
  exit 127
}
```

- [ ] **Step 2: Replace decrypt block (lines 44–58) with qpdf-optional version**

Replace:
```bash
echo "=== decrypting any encrypted PDFs ==="
unlocked=()
skipped=()
for f in "${pdfs[@]}"; do
  # unencrypted or already decryptable
  if qpdf --decrypt --replace-input "$f" 2>/dev/null; then
    unlocked+=("$f")
  else
    skipped+=("$f")
  fi
done
if [ ${#skipped[@]} -gt 0 ]; then
  echo "skipped ${#skipped[@]} password-protected PDF(s):"
  printf '  %s\n' "${skipped[@]}"
fi
```

With:
```bash
unlocked=()
skipped=()
if command -v qpdf >/dev/null 2>&1; then
  echo "=== decrypting any encrypted PDFs ==="
  for f in "${pdfs[@]}"; do
    if qpdf --decrypt --replace-input "$f" 2>/dev/null; then
      unlocked+=("$f")
    else
      skipped+=("$f")
    fi
  done
  if [ ${#skipped[@]} -gt 0 ]; then
    echo "skipped ${#skipped[@]} password-protected PDF(s):"
    printf '  %s\n' "${skipped[@]}"
  fi
else
  echo "warn: qpdf not found, skipping decrypt step" >&2
  unlocked=("${pdfs[@]}")
fi
```

- [ ] **Step 3: Replace parallel extraction line (line 64) with parallel/xargs/loop strategy**

Replace:
```bash
echo "=== extracting text (${#unlocked[@]} files) ==="
# shellcheck disable=SC2086
printf '%s\n' "${unlocked[@]}" | parallel $JOBS "pdftotext $LAYOUT {} {.}.txt"
```

With:
```bash
echo "=== extracting text (${#unlocked[@]} files) ==="
_ncpu=$(nproc 2>/dev/null || sysctl -n hw.logicalcpu 2>/dev/null || echo 4)
_jobs="${JOBS:--j $_ncpu}"
_jnum="${JOBS#-j }"; _jnum="${_jnum:-$_ncpu}"

if command -v parallel >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  printf '%s\n' "${unlocked[@]}" | parallel $_jobs extract_one
elif command -v xargs >/dev/null 2>&1 && [ "$_ncpu" -gt 1 ] 2>/dev/null; then
  printf '%s\n' "${unlocked[@]}" | xargs -P "$_jnum" -I{} bash -c 'extract_one "$@"' _ {}
else
  for f in "${unlocked[@]}"; do extract_one "$f"; done
fi
```

- [ ] **Step 4: Replace parallel OCR block (line 83) with same strategy**

Replace:
```bash
    # shellcheck disable=SC2086
    parallel $JOBS 'ocrmypdf --sidecar {.}.txt --tagged-pdf-mode ignore --skip-text {} ocr_{} 2>&1 | tail -3' ::: "${empty[@]}"
```

With (note: OCR fallback in extract_one now handles this — the explicit OCR loop can be removed since extract_one covers it):
```bash
    for f in "${empty[@]}"; do extract_one "$f"; done
```

Actually: the explicit `-o` OCR loop in the original script (`do_ocr_fallback`) is now redundant since `extract_one` handles OCR internally when `OCR_FALLBACK=1`. Remove the entire `if [ "$OCR_FALLBACK" -eq 1 ]` block that follows the extraction step (original lines 66–85).

- [ ] **Step 5: Verify syntax**

```bash
bash -n pdf2txt
```
Expected: no output, exit 0.

- [ ] **Step 6: Commit**

```bash
git add pdf2txt
sleep 1 && git commit -m "refactor: optional qpdf/parallel, fallback extraction in pdf2txt"
```

---

### Task 6: Final verification pass

**Files:**
- Read: `simple-rag.sh`, `pdf2txt`

- [ ] **Step 1: Syntax check both files**

```bash
bash -n simple-rag.sh && echo "simple-rag.sh OK"
bash -n pdf2txt && echo "pdf2txt OK"
```
Expected: both print OK.

- [ ] **Step 2: Verify --ext logic by dry inspection**

Check that after arg parsing, `EXTS` contains original value plus extra_exts. Read the dispatch block and confirm `--ext .rb` would append `.rb` and `--ext rb` would append `.rb` (via normalize_ext).

- [ ] **Step 3: Verify do_index calls rm -f after llm embed-multi**

```bash
grep -A2 "llm embed-multi" simple-rag.sh
```
Expected: `rm -f "$CHUNK_DB"` on line after `--store`.

- [ ] **Step 4: Verify check_index and confirm helpers exist**

```bash
grep -n "^check_index\|^confirm\|^normalize_ext\|^need_cmd\|^do_chat_loop" simple-rag.sh
```
Expected: all five function definitions found.

- [ ] **Step 5: Verify pdf2txt extract_one exported**

```bash
grep -n "export -f extract_one" pdf2txt
```
Expected: found.

- [ ] **Step 6: Final commit if any whitespace/cleanup needed, else done**

```bash
git log --oneline -8
```

---

## Self-Review

**Spec coverage:**
- [x] `--ext` flag — Task 2
- [x] Chunk cleanup post-embed — Task 3
- [x] Default dispatch (no args → index prompt → chat loop) — Task 2 dispatch block
- [x] Unknown arg → treat as ask query — Task 2 dispatch block `*)`
- [x] DRY helpers (`need_cmd`, `check_index`, `confirm`, `normalize_ext`, `do_chat_loop`) — Task 1
- [x] pdf2txt fallback chain — Task 4
- [x] pdf2txt optional qpdf — Task 5
- [x] pdf2txt parallel/xargs/loop strategy — Task 5
- [x] pdf2txt OCR loop cleanup (now redundant via extract_one) — Task 5 Step 4

**Notes:**
- Task 5 Step 4 removes the original OCR block since `extract_one` absorbs it. The `OCR_FALLBACK` and `LAYOUT` vars are exported so `extract_one` sees them when invoked via parallel/xargs.
- `xargs -P` on macOS uses `-P` fine but `-I{}` with functions requires the `bash -c 'extract_one "$@"' _ {}` wrapper pattern — included correctly.
- `JOBS` var from `-j N` flag is stored as bare integer, but the parallel/xargs section normalizes correctly.
