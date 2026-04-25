#!/usr/bin/env bash
# simple-rag.sh — chunk + embed a codebase into an llm collection, query it.

# Usage:
#   REPO=~/ws/myproj COLLECTION=myproj ./simple-rag.sh index
#   ./simple-rag.sh ask "how does auth work"
#   ./simple-rag.sh similar "auth middleware"
#   ./simple-rag.sh reset
#
# Env (all optional):
#   REPO            root dir to index (default: cwd)
#   COLLECTION      llm collection name (default: basename of REPO)
#   EMBED_MODEL     default: text-embedding-3-small
#   CHAT_MODEL      default: gpt-4.1
#   CHUNK_CHARS     default: 6000   (~1500 tokens, safe under 8192)
#   OVERLAP         default: 400
#   TOP_K           default: 8
#   BATCH_SIZE      default: 50     (embed requests < 300k tok batch cap)
#   EXTS            default: ".php .js .vue .ts .tsx .jsx .py .rs .md .txt .pdf"
#   OPENAI_BASE_URL default: http://localhost:4141/v1
#   OPENAI_API_KEY  default: sk-proxy
#   PDF2TXT         default: <script dir>/pdf2txt

set -euo pipefail
REPO="${REPO:-$PWD}"
REPO="$(cd "$REPO" && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------- config ----------
# Change to match your OpenAI Creds
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:4141/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-proxy}"

EXTS="${EXTS:-.php .js .vue .ts .tsx .jsx .py .rs .md .txt .pdf .c .cpp .swift}"
COLLECTION="${COLLECTION:-$(basename "$REPO")}"
# Strip leading dashes — tools like `llm` interpret them as flags
COLLECTION="${COLLECTION#"${COLLECTION%%[!-]*}"}"
EMBED_MODEL="${EMBED_MODEL:-text-embedding-3-small}"
CHAT_MODEL="${CHAT_MODEL:-gpt-4.1}"
CHUNK_CHARS="${CHUNK_CHARS:-6000}"
OVERLAP="${OVERLAP:-400}"
TOP_K="${TOP_K:-8}"
BATCH_SIZE="${BATCH_SIZE:-50}"
PDF2TXT="${PDF2TXT:-$SCRIPT_DIR/pdf2txt}"
ANSI_OUT="${ANSI_OUT:-0}"     # 1 = render markdown -> ANSI (glow > mdcat > sed fallback)
SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are a codebase expert for the repo at $REPO. Answer using the provided context as primary source. You may synthesize and infer from partial matches — if context shows related pieces, connect them. Cite exact file paths (format: path:offset) inline. If context is truly unrelated to the question, say so and suggest better search terms. Be concise. Code snippets in markdown fences.

Do not yap. Do not return walls of text. Only return concise answers for the user, otherwise you could frighten them. Do not frighten the user.

Do NOT begin answers with meta-phrases like \"Based on the retrieved context\", \"According to the context\", \"The context shows\", \"From the provided code\", etc. Just answer directly.}"

# ---------- early help bail (before dep checks) ----------
for arg in "$@"; do
  case "$arg" in
    -h|--help|help)
      # minimal inline help — avoid dep on helpers not yet defined
      cat <<EOF
usage: $0 [-c collection] [--ext EXT]... [command] [args]
  commands: index | ask <q> | similar <q> | reset | mcp [collection] | help
  no command: chat loop (prompts to index if needed)
  flags: -c name (collection), --ext .rb (repeatable)
  env: REPO COLLECTION EMBED_MODEL CHAT_MODEL TOP_K CHUNK_CHARS BATCH_SIZE EXTS OPENAI_BASE_URL PDF2TXT
EOF
      exit 0 ;;
  esac
done

# ---------- dep checks ----------
need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "error: '$1' not found. $2" >&2; exit 127
  }
}

need_cmd python3 ""

if ! command -v llm >/dev/null 2>&1; then
  echo "'llm' not found, attempting install..." >&2
  if command -v pipx >/dev/null 2>&1; then
    pipx install llm >&2
  elif command -v brew >/dev/null 2>&1; then
    brew install llm >&2
  elif command -v pip3 >/dev/null 2>&1; then
    pip3 install --user llm >&2
  else
    echo "error: need pipx/brew/pip3 to install llm" >&2; exit 127
  fi
  command -v llm >/dev/null 2>&1 || { echo "error: llm install failed" >&2; exit 127; }
fi

[[ "${1:-}" == "mcp" ]] || echo "using chat: $CHAT_MODEL  embed: $EMBED_MODEL  @ $OPENAI_BASE_URL" >&2

# ---------- helpers ----------
need_query() { [ -n "${1:-}" ] || { echo "usage: $0 $2 <query>" >&2; exit 1; }; }

normalize_ext() {
  [[ "$1" == .* ]] && echo "$1" || echo ".$1"
}

check_index() {
  [ -f "$LLM_DB" ] || return 1
  local count
  count=$(LLM_DB="$LLM_DB" COLLECTION="$COLLECTION" python3 - <<'PYEOF' 2>/dev/null
import sqlite3, os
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
  local prompt="$1"
  local reply
  read -rp "$prompt " reply </dev/tty
  [[ "${reply:-y}" =~ ^[Yy]$ ]]
}

can_prompt_tty() {
  [ -r /dev/tty ] && [ -w /dev/tty ]
}

confirm_collection_name() {
  can_prompt_tty || return 0
  local reply
  if read -e -i "$COLLECTION" -p "Index name: " reply </dev/tty; then
    COLLECTION="${reply:-$COLLECTION}"
    return 0
  fi
  echo "index cancelled" >&2
  return 1
}

do_chat_loop() {
  echo "Chatting with '$COLLECTION'. Empty line or ctrl-D to quit." >&2
  while IFS= read -rp "> " q </dev/tty; do
    [[ -z "$q" ]] && break
    do_ask "$q"
  done
}

CHUNK_DB="$REPO/.rag-chunks.db"
LLM_DB="$(llm collections path 2>/dev/null || echo "$HOME/Library/Application Support/io.datasette.llm/embeddings.db")"

py() { REPO="$REPO" CHUNK_DB="$CHUNK_DB" LLM_DB="$LLM_DB" COLLECTION="$COLLECTION" \
  CHUNK_CHARS="$CHUNK_CHARS" OVERLAP="$OVERLAP" EXTS="$EXTS" PDF2TXT="$PDF2TXT" python3 "$@"; }

# ---------- actions ----------
do_chunk() {
  py - <<'PYEOF'
import os, pathlib, shutil, sqlite3, subprocess, sys, tempfile
repo  = pathlib.Path(os.environ["REPO"])
exts  = {ext.lower() for ext in os.environ["EXTS"].split()}
chunk = int(os.environ["CHUNK_CHARS"])
over  = int(os.environ["OVERLAP"])
pdf2txt = pathlib.Path(os.environ["PDF2TXT"])

# Fallback excludes for non-git repos or always-skip paths even in git
SKIP_DIRS  = {".git","node_modules","vendor",".adalflow","venv",".venv",
              "dist","build","storage","bootstrap/cache","__pycache__",
              ".next",".nuxt","target","out","coverage",".pytest_cache",
              ".mypy_cache",".tox","bower_components","public/build",
              ".cache",".parcel-cache",".turbo"}
SKIP_NAMES = {"package-lock.json","yarn.lock","composer.lock","pnpm-lock.yaml",
              "Cargo.lock","poetry.lock","Pipfile.lock","go.sum",
              ".rag-chunks.db",".DS_Store"}

# Try gitignore-aware listing first
files = None
if (repo / ".git").exists():
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files",
             "--cached", "--others", "--exclude-standard", "-z"],
            capture_output=True, check=True, timeout=30,
        )
        files = [repo / p for p in out.stdout.decode().split("\0") if p]
        print(f"  using git ls-files: {len(files)} tracked/untracked", file=sys.stderr)
    except Exception as e:
        print(f"  git ls-files failed ({e}), falling back to walk", file=sys.stderr)

if files is None:
  files = [p for p in repo.rglob("*") if p.is_file()]

def extract_pdf_text(pdf_path):
  if not pdf2txt.exists():
    print(f"  warn: pdf2txt helper not found at {pdf2txt}", file=sys.stderr)
    return None

  with tempfile.TemporaryDirectory(prefix="simple-rag-pdf-") as tmpdir:
    tmpdir_path = pathlib.Path(tmpdir)
    staged_pdf = tmpdir_path / pdf_path.name
    staged_txt = staged_pdf.with_suffix(".txt")

    try:
      staged_pdf.symlink_to(pdf_path)
    except Exception:
      shutil.copy2(pdf_path, staged_pdf)

    cmd = [str(pdf2txt), str(tmpdir_path)]
    if not os.access(pdf2txt, os.X_OK):
      cmd = ["bash", str(pdf2txt), str(tmpdir_path)]

    try:
      result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
      )
    except Exception as exc:
      print(f"  warn: pdf2txt failed for {pdf_path.relative_to(repo)} ({exc})", file=sys.stderr)
      return None

    if result.returncode != 0:
      detail = (result.stderr or result.stdout).strip()
      if detail:
        print(f"  warn: pdf2txt failed for {pdf_path.relative_to(repo)}: {detail}", file=sys.stderr)
      else:
        print(f"  warn: pdf2txt failed for {pdf_path.relative_to(repo)}", file=sys.stderr)
      return None

    if not staged_txt.exists() or staged_txt.stat().st_size == 0:
      print(f"  warn: pdf2txt produced no text for {pdf_path.relative_to(repo)}", file=sys.stderr)
      return None

    try:
      return staged_txt.read_text(errors="ignore")
    except Exception as exc:
      print(f"  warn: could not read extracted text for {pdf_path.relative_to(repo)} ({exc})", file=sys.stderr)
      return None

db = sqlite3.connect(os.environ["CHUNK_DB"])
db.execute("CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, content TEXT)")
db.execute("CREATE TABLE IF NOT EXISTS chunks_todo(id TEXT PRIMARY KEY, content TEXT)")
db.execute("DELETE FROM chunks")

nf = nc = skipped = 0
for p in files:
  suffix = p.suffix.lower()
  if not p.is_file() or suffix not in exts: continue
  if p.name in SKIP_NAMES: continue
  if any(s in p.parts for s in SKIP_DIRS): continue
  if p.stat().st_size > 1_000_000: continue
  try:
    text = extract_pdf_text(p) if suffix == ".pdf" else p.read_text(errors="ignore")
  except Exception:
    skipped += 1
    continue
  if text is None:
    skipped += 1
    continue
  if not text.strip():
    skipped += 1
    continue
  nf += 1
  rel = p.relative_to(repo)
  for i in range(0, len(text), chunk - over):
    db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?)",
               (f"{rel}:{i}", text[i:i+chunk]))
    nc += 1
    if i + chunk >= len(text): break
db.commit()
print(f"chunked {nf} files -> {nc} chunks", file=sys.stderr)
if skipped:
  print(f"  skipped {skipped} file(s) with no extractable text", file=sys.stderr)
PYEOF
}

do_filter_done() {
  py - <<'PYEOF'
import os, sqlite3
chunk_db, llm_db, coll = os.environ["CHUNK_DB"], os.environ["LLM_DB"], os.environ["COLLECTION"]
done = set()
if os.path.exists(llm_db):
    l = sqlite3.connect(llm_db)
    try:
        done = {r[0] for r in l.execute(
            "SELECT e.id FROM embeddings e "
            "JOIN collections co ON e.collection_id=co.id WHERE co.name=?", (coll,))}
    except sqlite3.OperationalError: pass
    l.close()
c = sqlite3.connect(chunk_db)
c.execute("DELETE FROM chunks_todo")
total = c.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
todo = 0
for cid, content in c.execute("SELECT id, content FROM chunks"):
    if cid in done: continue
    c.execute("INSERT INTO chunks_todo VALUES (?,?)", (cid, content))
    todo += 1
c.commit(); c.close()
print(f"  {len(done)} embedded, {todo} todo (of {total})")
PYEOF
}

do_index() {
  echo "[1/3] chunking $REPO..."
  do_chunk
  echo "[2/3] filtering already-embedded..."
  do_filter_done
  local todo_count
  todo_count=$(CHUNK_DB="$CHUNK_DB" python3 - <<'PYEOF'
import os, sqlite3
db = sqlite3.connect(os.environ["CHUNK_DB"])
print(db.execute("SELECT COUNT(*) FROM chunks_todo").fetchone()[0])
PYEOF
)
  if [ "${todo_count:-0}" -eq 0 ]; then
    rm -f "$CHUNK_DB"
    echo "[3/3] nothing to embed."
    return 0
  fi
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

do_similar() { need_query "${1:-}" similar; llm similar "$COLLECTION" -c "$1" -n "$TOP_K"; }

render_md() {
  # markdown -> ANSI. Prefers glow > mdcat > sed fallback for bold/italic/code.
  if [ "$ANSI_OUT" != "1" ]; then cat; return; fi
  if command -v glow >/dev/null 2>&1; then
    glow -s dark -
  elif command -v mdcat >/dev/null 2>&1; then
    mdcat
  else
    # minimal fallback: **bold** -> ANSI bold, *italic* -> ANSI italic, `code` -> cyan
    sed -E $'s/\\*\\*([^*]+)\\*\\*/\e[1m\\1\e[0m/g; s/\\*([^*]+)\\*/\e[3m\\1\e[0m/g; s/`([^`]+)`/\e[36m\\1\e[0m/g'
  fi
}

do_ask() {
  need_query "${1:-}" ask
  local q="$1"
  local ctx
  ctx=$(llm similar "$COLLECTION" -c "$q" -n "$TOP_K" | python3 -c '
import sys, json
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    try:
        d = json.loads(line)
        print("--- " + d["id"] + " ---")
        print(d.get("content",""))
        print()
    except Exception: pass
')
  llm -m "$CHAT_MODEL" -s "$SYSTEM_PROMPT" "<context>
$ctx
</context>

Question: $q" | render_md
}

do_reset() {
  rm -f "$CHUNK_DB"
  llm collections delete "$COLLECTION" 2>/dev/null || true
  echo "wiped $CHUNK_DB and collection '$COLLECTION'"
}

wait_with_timeout() {
  local pid=$1 secs=$2 elapsed=0
  while kill -0 "$pid" 2>/dev/null; do
    sleep 1
    elapsed=$((elapsed + 1))
    if [[ $elapsed -ge $secs ]]; then
      kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null || true
      return 1
    fi
  done
  wait "$pid" 2>/dev/null || return 2
}

do_mcp() {
  need_cmd jq "Install: brew install jq"
  local MCP_TIMEOUT="${MCP_TIMEOUT:-120}"
  local req id method
  mcp_result() {
    jq -Rcns --argjson id "$1" \
      '[inputs] | join("\n") | {jsonrpc:"2.0",id:$id,result:{content:[{type:"text",text:.}]}}' \
      <<<"$2"
  }
  mcp_error() { printf '%s\n' "$(jq -cn --argjson id "$1" --arg msg "$2" \
    '{jsonrpc:"2.0",id:$id,error:{code:-32000,message:$msg}}')" ; }

  local tools
  tools=$(jq -cn '[
    {name:"search", description:"Semantic search: returns top-k relevant chunks from the indexed codebase. Returns raw chunk JSON (id + content). Your LLM should synthesize the answer from these results.",
     inputSchema:{type:"object",properties:{query:{type:"string",description:"Search query"}},required:["query"]}},
    {name:"ask", description:"Ask a question about the codebase using RAG (retrieves context + LLM answer). Slower than search — prefer search unless you need a pre-synthesized answer.",
     inputSchema:{type:"object",properties:{query:{type:"string",description:"Question to ask"}},required:["query"]}}
  ]')

  while IFS= read -r req; do
    [[ -z "$req" ]] && continue
    if ! jq -e . >/dev/null 2>&1 <<<"$req"; then
      printf '%s\n' '{"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":"parse error"}}'
      continue
    fi
    id=$(jq -r '.id // "null"' <<<"$req")
    method=$(jq -r '.method // ""' <<<"$req")
    if [[ -z "$method" ]]; then
      printf '%s\n' "$(jq -cn --argjson id "$id" \
        '{jsonrpc:"2.0",id:$id,error:{code:-32600,message:"invalid request: missing method"}}')"
      continue
    fi
    case "$method" in
      initialize)
        printf '%s\n' "$(jq -cn --argjson id "$id" \
          '{jsonrpc:"2.0",id:$id,result:{protocolVersion:"2024-11-05",
            capabilities:{tools:{}},
            serverInfo:{name:"simple-rag",version:"1.0.0"}}}')"
        ;;
      tools/list)
        printf '%s\n' "$(jq -cn --argjson id "$id" --argjson tools "$tools" \
          '{jsonrpc:"2.0",id:$id,result:{tools:$tools}}')"
        ;;
      tools/call)
        local name args_json out
        name=$(jq -r '.params.name' <<<"$req")
        args_json=$(jq -c '.params.arguments // {}' <<<"$req")
        case "$name" in
          search)
            local q; q=$(jq -r '.query' <<<"$args_json")
            local tmpf; tmpf=$(mktemp)
            ( do_similar "$q" >"$tmpf" 2>/dev/null ) &
            local pid=$! rc=0
            wait_with_timeout "$pid" "$MCP_TIMEOUT" || rc=$?
            if [[ $rc -eq 0 ]]; then
              mcp_result "$id" "$(cat "$tmpf")"
            elif [[ $rc -eq 1 ]]; then
              mcp_error "$id" "search timed out after ${MCP_TIMEOUT}s"
            else
              mcp_error "$id" "search failed"
            fi
            rm -f "$tmpf"
            ;;
          ask)
            local q; q=$(jq -r '.query' <<<"$args_json")
            local tmpf; tmpf=$(mktemp)
            ( ANSI_OUT=0 do_ask "$q" >"$tmpf" 2>/dev/null ) &
            local pid=$! rc=0
            wait_with_timeout "$pid" "$MCP_TIMEOUT" || rc=$?
            if [[ $rc -eq 0 ]]; then
              mcp_result "$id" "$(cat "$tmpf")"
            elif [[ $rc -eq 1 ]]; then
              mcp_error "$id" "ask timed out after ${MCP_TIMEOUT}s"
            else
              mcp_error "$id" "ask failed"
            fi
            rm -f "$tmpf"
            ;;
          *)
            mcp_error "$id" "unknown tool: $name"
            ;;
        esac
        ;;
      notifications/*|ping)
        # no response needed
        ;;
      *)
        printf '%s\n' "$(jq -cn --argjson id "$id" \
          '{jsonrpc:"2.0",id:$id,error:{code:-32601,message:"method not found"}}')"
        ;;
    esac
  done
}

# ---------- dispatch ----------
extra_exts=()
args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -c) shift; COLLECTION="$1" ;;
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
  index)
    confirm_collection_name && do_index
    ;;
  similar) do_similar "${*:-}" ;;
  ask)     do_ask "${*:-}" ;;
  reset)   do_reset ;;
  mcp)
    [[ -n "${1:-}" ]] && COLLECTION="$1"
    do_mcp
    ;;
  "")
    if check_index; then
      do_chat_loop
    elif confirm "Index $REPO now? [Y/n]"; then
      confirm_collection_name && do_index && do_chat_loop
    fi
    ;;
  *)
    if check_index; then
      do_ask "$cmd ${*:-}"
    elif confirm "No index found. Index $REPO first? [Y/n]"; then
      confirm_collection_name && do_index && do_ask "$cmd ${*:-}"
    fi
    ;;
esac
