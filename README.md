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

## Bash CLI

From a Git checkout, run `make install` to copy the standalone Bash CLI to `~/.local/bin/rag` and install its PDF helper. Bash uses a separate index from Python.
