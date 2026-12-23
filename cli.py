"""CLI entry point: argparse dispatch, chat loop, MCP server."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path


def _sigint_handler(sig, frame):
    print("\ninterrupted.", file=sys.stderr)
    sys.exit(130)


signal.signal(signal.SIGINT, _sigint_handler)

from openai import OpenAI

from silly_rag import __version__
from silly_rag.chunk import chunk_repo, EXT_LANG, PROSE_EXTS
from silly_rag.config import db_path as default_db_path
from silly_rag.config import load_settings, resolve_api_settings
from silly_rag.store import Store

DEFAULT_EXTS = (
    ".php .js .vue .ts .tsx .jsx .py .rs .md .txt .pdf "
    ".c .cpp .h .hpp .swift .go .rb .java .kt .cs"
)

DEFAULT_SYSTEM_PROMPT = """\
You are a codebase expert. Answer using the provided context as primary source. \
Each chunk begins with a header (# file/lang/symbol/lines) — use it to cite exact \
file paths inline as path:line. You may synthesize across chunks. If context is \
unrelated to the question, say so and suggest better search terms. Be concise. \
Code in markdown fences.

Do not yap. Do not return walls of text. Only return concise answers.

Do NOT begin answers with meta-phrases like "Based on the retrieved context", \
"According to the context", etc. Just answer directly."""


def _missing_key(args, name: str) -> None:
    message = f"Set {name} in the environment or silly-rag/config.env."
    if args.mcp_mode:
        raise ValueError(message)
    raise SystemExit(message)


def _embedding_client(args) -> OpenAI:
    if not args.embed_api_key:
        _missing_key(args, "EMBED_API_KEY")
    return OpenAI(base_url=args.embed_base_url, api_key=args.embed_api_key)


def _chat_client(args) -> OpenAI:
    if not args.api_key:
        _missing_key(args, "OPENAI_API_KEY")
    return OpenAI(base_url=args.base_url, api_key=args.api_key)


def _store(args) -> Store:
    return Store(args.db)


def _embed_query(client: OpenAI, model: str, text: str) -> list[float]:
    resp = client.embeddings.create(input=[text], model=model)
    return resp.data[0].embedding


def _can_prompt_tty() -> bool:
    try:
        fd = os.open("/dev/tty", os.O_RDWR)
        os.close(fd)
        return True
    except OSError:
        return False


def _confirm(prompt: str) -> bool:
    if not _can_prompt_tty():
        return True
    try:
        with open("/dev/tty", "r") as tty:
            sys.stderr.write(prompt + " ")
            sys.stderr.flush()
            reply = tty.readline().strip()
            return reply.lower() in ("", "y", "yes")
    except (OSError, EOFError):
        return True


def _confirm_collection(collection: str) -> str:
    if not _can_prompt_tty():
        return collection
    try:
        with open("/dev/tty", "r") as tty:
            sys.stderr.write(f"Index name [{collection}]: ")
            sys.stderr.flush()
            reply = tty.readline().strip()
            return reply or collection
    except (OSError, EOFError):
        return collection


def _render_md(text: str, ansi_out: bool) -> str:
    if not ansi_out:
        return text
    for cmd in (["glow", "-s", "dark", "-"], ["mdcat"]):
        if shutil.which(cmd[0]):
            try:
                r = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=10)
                if r.returncode == 0:
                    return r.stdout
            except Exception:
                pass
    return text


# -- commands --

def cmd_index(args):
    collection = args.collection
    if not args.mcp_mode:
        collection = _confirm_collection(collection)
    repo = Path(args.repo)
    exts = {e.strip() for e in args.exts.split() if e.strip()}

    print(f"[1/3] chunking {repo} (budget={args.chunk_chars}c, ast={args.use_ast})...", file=sys.stderr)
    chunks = chunk_repo(
        repo=repo,
        exts=exts,
        budget=args.chunk_chars,
        prose_overlap=args.prose_overlap,
        use_ast=args.use_ast,
        verbose=args.verbose,
    )

    store = _store(args)
    store.set_repo_path(collection, args.repo)
    existing = store.embedded_ids(collection)
    todo = [(cid, content) for cid, content in chunks if cid not in existing]
    print(f"[2/3] {len(existing)} embedded, {len(todo)} todo (of {len(chunks)})", file=sys.stderr)

    if not todo:
        print("[3/3] nothing to embed.", file=sys.stderr)
        store.close()
        return

    client = _embedding_client(args)
    print(f"[3/3] embedding -> '{collection}' via {args.embed_base_url}...", file=sys.stderr)
    store.embed_and_store(collection, todo, client, args.embed_model, args.batch_size, repo_path=args.repo)
    store.close()
    print("done.", file=sys.stderr)


def cmd_search(args):
    client = _embedding_client(args)
    store = _store(args)
    query_vec = _embed_query(client, args.embed_model, args.query)
    results = store.similar(args.collection, query_vec, args.top_k)
    store.close()
    for r in results:
        print(json.dumps(r))


def cmd_ask(args, query: str | None = None):
    q = query or args.query
    client = _embedding_client(args)
    store = _store(args)

    query_vec = _embed_query(client, args.embed_model, q)
    results = store.similar(args.collection, query_vec, args.top_k)
    store.close()

    ctx_parts = []
    for r in results:
        ctx_parts.append(f"--- {r['id']} ---\n{r['content']}\n")
    ctx = "\n".join(ctx_parts)

    system = args.system_prompt or DEFAULT_SYSTEM_PROMPT
    resp = _chat_client(args).chat.completions.create(
        model=args.chat_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"<context>\n{ctx}\n</context>\n\nQuestion: {q}"},
        ],
        stream=True,
    )

    full = []
    for chunk in resp:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta.content or ""
        full.append(delta)
        if not args.ansi_out:
            sys.stdout.write(delta)
            sys.stdout.flush()

    text = "".join(full)
    if args.ansi_out:
        sys.stdout.write(_render_md(text, True))
    sys.stdout.write("\n")


def cmd_reset(args):
    store = _store(args)
    n = store.delete_collection(args.collection)
    remaining = store.db.execute("SELECT COUNT(*) FROM collections").fetchone()[0]
    db_file = store.db_path
    store.close()
    if remaining == 0:
        db_file.unlink(missing_ok=True)
    print(f"wiped collection '{args.collection}' ({n} embeddings)")


def cmd_list(args):
    store = _store(args)
    collections = store.list_collections()
    store.close()
    if not collections:
        print("no collections.", file=sys.stderr)
        return
    # column widths
    nw = max(len(c["name"]) for c in collections)
    pw = max(len(c["repo_path"] or "") for c in collections)
    print(f"{'NAME':<{nw}}  {'REPO':<{pw}}  {'CHUNKS':>6}  MODEL", file=sys.stderr)
    for c in collections:
        print(f"{c['name']:<{nw}}  {(c['repo_path'] or '?'):<{pw}}  {c['chunks']:>6}  {c['model'] or '?'}")


def cmd_chat(args):
    store = _store(args)
    has_index = store.count(args.collection) > 0
    store.close()

    if not has_index:
        if _confirm(f"No index for '{args.collection}'. Index {args.repo} now? [Y/n]"):
            args.mcp_mode = False
            cmd_index(args)
        else:
            return

    print(f"Chatting with '{args.collection}'. Empty line or ctrl-D to quit.", file=sys.stderr)
    try:
        while True:
            try:
                q = input("> ")
            except EOFError:
                break
            if not q.strip():
                break
            cmd_ask(args, query=q)
    except KeyboardInterrupt:
        print()


def cmd_mcp(args):
    tools = [
        {
            "name": "search",
            "description": "Semantic search: returns top-k relevant chunks. Each chunk has a header (file/lang/symbol/lines).",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Search query"}},
                "required": ["query"],
            },
        },
        {
            "name": "ask",
            "description": "Ask a question about the codebase (RAG: retrieve + LLM answer). Slower than search.",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Question to ask"}},
                "required": ["query"],
            },
        },
    ]

    mcp_timeout = args.mcp_timeout

    def _result(req_id, text):
        return json.dumps({
            "jsonrpc": "2.0", "id": req_id,
            "result": {"content": [{"type": "text", "text": text}]},
        })

    def _error(req_id, msg, code=-32000):
        return json.dumps({
            "jsonrpc": "2.0", "id": req_id,
            "error": {"code": code, "message": msg},
        })

    def _run_with_timeout(fn, timeout):
        result = [None]
        error = [None]

        def target():
            try:
                result[0] = fn()
            except Exception as e:
                error[0] = str(e)

        t = threading.Thread(target=target, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            return None, "timed out"
        if error[0]:
            return None, error[0]
        return result[0], None

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({
                "jsonrpc": "2.0", "id": None,
                "error": {"code": -32700, "message": "parse error"},
            }), flush=True)
            continue

        req_id = req.get("id")
        method = req.get("method", "")

        if not method:
            print(_error(req_id, "invalid request: missing method", -32600), flush=True)
            continue

        if method == "initialize":
            print(json.dumps({
                "jsonrpc": "2.0", "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "silly-rag", "version": __version__},
                },
            }), flush=True)
        elif method == "tools/list":
            print(json.dumps({
                "jsonrpc": "2.0", "id": req_id,
                "result": {"tools": tools},
            }), flush=True)
        elif method == "tools/call":
            name = req.get("params", {}).get("name")
            tool_args = req.get("params", {}).get("arguments", {})
            q = tool_args.get("query", "")

            if name == "search":
                def do_search():
                    client = _embedding_client(args)
                    store = _store(args)
                    qv = _embed_query(client, args.embed_model, q)
                    results = store.similar(args.collection, qv, args.top_k)
                    store.close()
                    return "\n".join(json.dumps(r) for r in results)

                out, err = _run_with_timeout(do_search, mcp_timeout)
                if err:
                    print(_error(req_id, f"search failed: {err}"), flush=True)
                else:
                    print(_result(req_id, out), flush=True)

            elif name == "ask":
                def do_ask():
                    client = _embedding_client(args)
                    store = _store(args)
                    qv = _embed_query(client, args.embed_model, q)
                    results = store.similar(args.collection, qv, args.top_k)
                    store.close()
                    ctx = "\n".join(f"--- {r['id']} ---\n{r['content']}\n" for r in results)
                    system = args.system_prompt or DEFAULT_SYSTEM_PROMPT
                    resp = _chat_client(args).chat.completions.create(
                        model=args.chat_model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": f"<context>\n{ctx}\n</context>\n\nQuestion: {q}"},
                        ],
                    )
                    return resp.choices[0].message.content

                out, err = _run_with_timeout(do_ask, mcp_timeout)
                if err:
                    print(_error(req_id, f"ask failed: {err}"), flush=True)
                else:
                    print(_result(req_id, out), flush=True)
            else:
                print(_error(req_id, f"unknown tool: {name}"), flush=True)

        elif method.startswith("notifications/") or method == "ping":
            pass
        else:
            print(_error(req_id, "method not found", -32601), flush=True)


def main():
    settings = load_settings()
    parser = argparse.ArgumentParser(
        prog="silly-rag",
        description="AST-aware code chunker + RAG for codebases",
    )
    parser.add_argument("-c", "--collection", default=settings.get("COLLECTION"),
                        help="Collection name (default: basename of REPO)")
    parser.add_argument("--repo", default=settings.get("REPO", os.getcwd()),
                        help="Root dir to index")
    parser.add_argument("--ext", action="append", dest="extra_exts", default=[],
                        help="Additional file extensions (repeatable)")
    parser.add_argument("--embed-model", default=settings.get("EMBED_MODEL", "text-embedding-3-small"))
    parser.add_argument("--chat-model", default=settings.get("CHAT_MODEL", "gpt-4.1"))
    parser.add_argument("--chunk-chars", type=int, default=int(settings.get("CHUNK_CHARS", "1800")))
    parser.add_argument("--prose-overlap", type=int, default=int(settings.get("PROSE_OVERLAP", settings.get("OVERLAP", "200"))))
    parser.add_argument("--top-k", type=int, default=int(settings.get("TOP_K", "8")))
    parser.add_argument("--batch-size", type=int, default=int(settings.get("BATCH_SIZE", "50")))
    parser.add_argument("--no-ast", action="store_true", default=settings.get("USE_AST", "1") == "0")
    parser.add_argument("--base-url", help="Chat endpoint (OPENAI_BASE_URL)")
    parser.add_argument("--api-key", help="Chat credential (OPENAI_API_KEY)")
    parser.add_argument("--embed-base-url", help="Embedding endpoint (EMBED_BASE_URL)")
    parser.add_argument("--embed-api-key", help="Embedding credential (EMBED_API_KEY)")
    parser.add_argument("--db", default=settings.get("SRAG_DB", str(default_db_path())),
                        help=f"Embeddings DB path (default: {default_db_path()})")
    parser.add_argument("--ansi", action="store_true", default=settings.get("ANSI_OUT", "0") == "1",
                        dest="ansi_out")
    parser.add_argument("--system-prompt", default=settings.get("SYSTEM_PROMPT", ""))
    parser.add_argument("-v", "--verbose", action="count", default=0,
                        help="Verbosity: -v files, -vv chunks, -vvv chunk content")

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("index", help="Chunk and embed the repo")
    p_search = sub.add_parser("search", help="Semantic similarity search")
    p_search.add_argument("query", nargs="?", default="")
    p_ask = sub.add_parser("ask", help="RAG ask (retrieve + LLM answer)")
    p_ask.add_argument("query", nargs="?", default="")
    sub.add_parser("reset", help="Delete collection and embeddings")
    sub.add_parser("list", help="List all indexed collections")
    p_mcp = sub.add_parser("mcp", help="Run as MCP server (stdio)")
    p_mcp.add_argument("mcp_collection", nargs="?", default=None)
    sub.add_parser("chat", help="Interactive chat loop")

    args = parser.parse_args()
    resolve_api_settings(args, settings)
    args.mcp_timeout = int(settings.get("MCP_TIMEOUT", "120"))

    args.repo = str(Path(args.repo).resolve())
    if args.collection is None:
        store = Store(args.db)
        resolved = store.collection_for_repo(args.repo)
        store.close()
        args.collection = resolved or Path(args.repo).name.lstrip("-")
    args.use_ast = not args.no_ast
    args.mcp_mode = False

    exts_str = settings.get("EXTS", DEFAULT_EXTS)
    for ext in args.extra_exts:
        ext = ext if ext.startswith(".") else f".{ext}"
        exts_str += f" {ext}"
    args.exts = exts_str

    if args.command not in ("mcp", "list"):
        print(f"chat: {args.chat_model} @ {args.base_url}  "
              f"embeddings: {args.embed_model} @ {args.embed_base_url}", file=sys.stderr)

    if args.command == "index":
        cmd_index(args)
    elif args.command == "list":
        cmd_list(args)
    elif args.command == "search":
        if not args.query:
            parser.error("search requires a query")
        cmd_search(args)
    elif args.command == "ask":
        if not args.query:
            parser.error("ask requires a query")
        cmd_ask(args)
    elif args.command == "reset":
        cmd_reset(args)
    elif args.command == "mcp":
        if hasattr(args, "mcp_collection") and args.mcp_collection:
            args.collection = args.mcp_collection
        args.mcp_mode = True
        cmd_mcp(args)
    elif args.command == "chat":
        cmd_chat(args)
    elif args.command is None:
        cmd_chat(args)
    else:
        # treat unknown command as ask query
        args.query = args.command
        cmd_ask(args)
