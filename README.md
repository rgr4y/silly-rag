# silly-rag

Search a local codebase or ask questions about it from the command line. The Python CLI uses Tree-sitter for syntax-aware chunks and stores embeddings in SQLite. It also provides an MCP server over standard input and output.

## Python CLI

Install with Python 3.10 or newer using `python -m pip install silly-rag`. For a local checkout, use `python -m pip install -e .`. The optional `fast` extra enables NumPy.

Set `OPENAI_API_KEY` in your environment or create a private Bash settings file at `~/.config/silly-rag/config.env`. If `XDG_CONFIG_HOME` is set, the file lives under that directory instead. Only use a file you trust. Both CLIs execute it as Bash. They also read the previous `~/.config/simple-rag/config.env` when the new file is absent.

To start from [config.env.example](https://github.com/rgr4y/silly-rag/blob/main/config.env.example), run these commands in a checkout. They preserve an existing config.

```bash
config_dir="${XDG_CONFIG_HOME:-$HOME/.config}/silly-rag"
mkdir -p "$config_dir"
test -e "$config_dir/config.env" || install -m 600 config.env.example "$config_dir/config.env"
```

Set your API key in the private copy or export it in your shell. The example retrieves 12 chunks and uses a 1,800-character chunk budget. Reindex after changing chunk settings.

```bash
silly-rag index
silly-rag search "authentication"
silly-rag ask "How does authentication work?"
silly-rag mcp
```

Run these commands inside the repository you want to search. The short alias is `srag`. The earlier `simple-rag` command remains available. For optional PDF extraction, install Poppler and use `pdf2txt --help`.

Chat and embeddings default to the OpenAI API. Set `OPENAI_BASE_URL` and `CHAT_MODEL` to customize chat. Use `EMBED_BASE_URL`, `EMBED_API_KEY` and `EMBED_MODEL` for a separate embedding service. Indexing sends source text to the embedding service. Answers send retrieved excerpts to the chat service.

### MCP server

`srag mcp [collection]` serves `search` and `ask` over standard input and output. On startup it writes its version and transport to standard error. Pass `--port PORT`, or set `MCP_PORT` in `config.env`, to serve stateless Streamable HTTP at `http://127.0.0.1:PORT/mcp` instead. Port 0 picks a free port, and the banner shows which one. `--host` or `MCP_HOST` changes the bind address. The server has no authentication and rejects browser requests from non-local origins, so keep it on localhost. `--stdio` ignores `MCP_PORT`.

```bash
srag mcp --port 8765
claude mcp add --transport http srag http://127.0.0.1:8765/mcp
```

### Incremental indexing and search

Run `srag index` again after editing the repository. It compares chunk text and IDs, embeds only new or changed chunks, and removes stale chunks from the selected collection. A successful scan defines the full collection, so narrowing `EXTS` also removes excluded files. Failed scans and incomplete embedding batches leave the earlier index available. A concurrent database update cancels publication. Retry the command in that case.

Python checks the configured model ID, vector dimensions and document format against collection metadata. Earlier collections with matching model and dimensions use the original raw document format. If you reuse one model name for different weights, set a distinct `EMBED_SPACE` or `--embed-space` and use a separate collection. An endpoint URL alone does not identify the weights. Qwen3 Embedding queries are embedded twice in one request, once with a source-code retrieval instruction and once with a documentation one; each chunk scores by its better match. Indexed document text stays unchanged, so this needs no reindex.

With OpenRouter, one model name can be served by several providers at different precisions, so mixed providers mean mixed vectors. Set `EMBED_PROVIDER` or `--embed-provider` to one provider slug, such as `nebius`. Every embedding request then sets `provider.only` to that slug, disables fallbacks, and sets `data_collection` to `deny`. A request fails rather than reach another provider. The slug becomes part of the collection's document format, so changing or removing it requires a new collection. Use this setting only with OpenRouter. Other endpoints may reject the routing field.

Set `EMBED_CONCURRENCY` or `--embed-concurrency` to keep several embedding requests in flight while indexing. Batches are staged in their original order, and any failed request discards the whole run, leaving the previous index in place.

```bash
srag search "order validation" --max-per-file 2
srag ask "Where are orders validated?" --diverse
srag explain "order validation" --top-k 12 --diverse
srag explain "order validation" --json
```

`--diverse` selects at most one chunk per file. Set `MAX_PER_FILE` to share a cap across search, ask, chat, explain and MCP. The default of zero allows any number per file. A cap can yield fewer than the requested results. Explain sends one embedding request, skips chat, and reports scores, file counts and timings without printing source content.

### Path filters, boosts and exclusions

Globs match the file path relative to the repository and use `fnmatch`, where `*` also matches `/`. Patterns cannot contain spaces.

```bash
srag explain "order validation" --only 'app/*' --only 'config/*'
srag search "order validation" --boost 'docs/*=-0.05' --boost 'tests/*=-0.05'
srag --exclude 'public/vendor/*' index
```

`--only` searches matching files and nothing else. `--boost GLOB=DELTA` adds `DELTA` to the cosine similarity of matching files before ranking. Similarity ranges from -1 to 1, and nearby results often differ by a few hundredths, so start with small values. The first matching rule applies. Command-line boosts come before `PATH_BOOST`, so they override it for the same files. Results report `score`, the ranking value, and `similarity`, the raw cosine.

MCP `search` and `ask` accept optional `only` and `boost` arrays with the same syntax, so the calling agent can scope each query to implementation or documentation. Per-call boosts come before configured ones. A per-call `only` replaces the configured one.

`EXCLUDE` and `--exclude` keep matching files out of the index. Use them for vendored or generated files that a repository commits. Exclusion changes the scan, so the next `srag index` removes matching chunks without embedding anything. Removing a pattern re-embeds those files.

### Evaluating retrieval

`srag eval` scores the current settings against a JSON file of questions and expected files. Use an object that maps each question to one path, or a list of `{"query": ..., "expect": [paths]}` objects.

```json
{"Where are orders validated before checkout?": "src/orders/validate.py"}
```

```bash
srag eval questions.json
srag eval questions.json --boost 'docs/*=-0.05' --json
```

It embeds every question once, ranks the full collection and reports each expected file's rank among distinct files. It also reports mean reciprocal rank, hits at 1, 5 and 10, and whether the file appears in the `--top-k` and `--max-per-file` selection that search and ask would return. Eval prints no source content. Compare settings on the same collection, and include questions whose answers live in documentation before demoting `docs/`.

## Bash CLI

From a Git checkout, `make install` copies the standalone Bash CLI to `~/.local/bin/rag`, installs its PDF helper, and installs the Python CLI with `python3 -m pip`. Use `make install-bash` or `make install-py` for one of them, and `PYTHON=...` to choose the interpreter. `make bump` raises the patch version in `pyproject.toml` and `__init__.py`; pass `PART=minor` or `PART=major` for the others. Bash uses a separate index from Python.
