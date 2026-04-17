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
#   EXTS            default: ".php .js .vue .ts .tsx .jsx .py .md"
#   OPENAI_BASE_URL default: http://localhost:4141/v1
#   OPENAI_API_KEY  default: sk-proxy

set -euo pipefail
REPO="${REPO:-$PWD}"
REPO="$(cd "$REPO" && pwd)"

# ---------- config ----------
# Change to match your OpenAI Creds
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://localhost:4141/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-proxy}"

COLLECTION="${COLLECTION:-$(basename "$REPO")}"
EMBED_MODEL="${EMBED_MODEL:-text-embedding-3-small}"
CHAT_MODEL="${CHAT_MODEL:-gpt-5.2}"
CHUNK_CHARS="${CHUNK_CHARS:-6000}"
OVERLAP="${OVERLAP:-400}"
TOP_K="${TOP_K:-8}"
BATCH_SIZE="${BATCH_SIZE:-50}"
EXTS="${EXTS:-.php .js .vue .ts .tsx .jsx .py .rs .md .txt}"
ANSI_OUT="${ANSI_OUT:-0}"     # 1 = render markdown -> ANSI (glow > mdcat > sed fallback)
SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are a codebase expert for the repo at $REPO. Answer using the provided context as primary source. You may synthesize and infer from partial matches — if context shows related pieces, connect them. Cite exact file paths (format: path:offset) inline. If context is truly unrelated to the question, say so and suggest better search terms. Be concise. Code snippets in markdown fences.

Do NOT begin answers with meta-phrases like \"Based on the retrieved context\", \"According to the context\", \"The context shows\", \"From the provided code\", etc. Just answer directly.}"

# ---------- early help bail (before dep checks) ----------
for arg in "$@"; do
  case "$arg" in
    -h|--help|help)
      # minimal inline help — avoid dep on helpers not yet defined
      cat <<EOF
usage: $0 [--ext EXT]... [command] [args]
  commands: index | ask <q> | similar <q> | reset | mcp | help
  no command: chat loop (prompts to index if needed)
  flags: --ext .rb (repeatable)
  env: REPO COLLECTION EMBED_MODEL CHAT_MODEL TOP_K CHUNK_CHARS BATCH_SIZE EXTS OPENAI_BASE_URL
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

echo "using chat: $CHAT_MODEL  embed: $EMBED_MODEL  @ $OPENAI_BASE_URL" >&2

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
       CHUNK_CHARS="$CHUNK_CHARS" OVERLAP="$OVERLAP" EXTS="$EXTS" python3 "$@"; }

# ---------- actions ----------
do_chunk() {
  py - <<'PYEOF'
import os, sqlite3, pathlib, subprocess, sys
repo  = pathlib.Path(os.environ["REPO"])
exts  = set(os.environ["EXTS"].split())
chunk = int(os.environ["CHUNK_CHARS"])
over  = int(os.environ["OVERLAP"])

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

db = sqlite3.connect(os.environ["CHUNK_DB"])
db.execute("CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, content TEXT)")
db.execute("CREATE TABLE IF NOT EXISTS chunks_todo(id TEXT PRIMARY KEY, content TEXT)")
db.execute("DELETE FROM chunks")

nf = nc = 0
for p in files:
    if not p.is_file() or p.suffix not in exts: continue
    if p.name in SKIP_NAMES: continue
    if any(s in p.parts for s in SKIP_DIRS): continue
    if p.stat().st_size > 1_000_000: continue
    try: text = p.read_text(errors="ignore")
    except Exception: continue
    if not text.strip(): continue
    nf += 1
    rel = p.relative_to(repo)
    for i in range(0, len(text), chunk - over):
        db.execute("INSERT OR REPLACE INTO chunks VALUES (?,?)",
                   (f"{rel}:{i}", text[i:i+chunk]))
        nc += 1
        if i + chunk >= len(text): break
db.commit()
print(f"chunked {nf} files -> {nc} chunks", file=sys.stderr)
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

do_mcp() {
  need_cmd jq "Install: brew install jq"
  local req id method
  mcp_result() { printf '%s\n' "$(jq -cn --argjson id "$1" --arg text "$2" \
    '{jsonrpc:"2.0",id:$id,result:{content:[{type:"text",text:$text}]}}')" ; }
  mcp_error() { printf '%s\n' "$(jq -cn --argjson id "$1" --arg msg "$2" \
    '{jsonrpc:"2.0",id:$id,error:{code:-32000,message:$msg}}')" ; }
  mcp_notify() { printf '%s\n' "$(jq -cn --arg method "$1" --argjson params "$2" \
    '{jsonrpc:"2.0",method:$method,params:$params}')" ; }

  mcp_notify "notifications/initialized" '{}'

  local tools
  tools=$(jq -cn '[
    {name:"index",  description:"Chunk and embed the repo into the vector collection",
     inputSchema:{type:"object",properties:{}}},
    {name:"search", description:"Semantic search: returns top-k relevant chunks from the indexed codebase",
     inputSchema:{type:"object",properties:{query:{type:"string",description:"Search query"}},required:["query"]}},
    {name:"reset",  description:"Wipe the collection and chunk db",
     inputSchema:{type:"object",properties:{}}}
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
          index)
            out=$(do_index 2>&1) && mcp_result "$id" "$out" || mcp_error "$id" "$out"
            ;;
          search)
            local q; q=$(jq -r '.query' <<<"$args_json")
            out=$(do_similar "$q" 2>&1) && mcp_result "$id" "$out" || mcp_error "$id" "$out"
            ;;
          reset)
            out=$(do_reset 2>&1) && mcp_result "$id" "$out" || mcp_error "$id" "$out"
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
  mcp)     do_mcp ;;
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
