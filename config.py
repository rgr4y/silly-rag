"""Single source of truth for paths and defaults."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

DEFAULT_DB_DIR = Path.home() / ".local" / "srag"
DEFAULT_DB_PATH = DEFAULT_DB_DIR / "embeddings.db"


def db_path() -> Path:
    """Return the embeddings DB path. Override with SRAG_DB env var."""
    override = os.environ.get("SRAG_DB")
    if override:
        return Path(override)
    return DEFAULT_DB_PATH


def load_settings() -> dict[str, str]:
    """Read the same trusted Bash config as rag, including conditional defaults."""
    settings = dict(os.environ)
    root = Path(settings.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    path = root / "silly-rag" / "config.env"
    if not path.exists():
        path = root / "simple-rag" / "config.env"
    if not path.is_file():
        return settings

    names = (
        "OPENAI_BASE_URL", "OPENAI_API_KEY", "CHAT_MODEL",
        "EMBED_BASE_URL", "EMBED_API_KEY", "EMBED_MODEL", "EMBED_SPACE", "MAX_PER_FILE",
        "EXCLUDE", "PATH_BOOST", "EMBED_PROVIDER", "EMBED_CONCURRENCY",
        "REPO", "COLLECTION", "EXTS", "CHUNK_CHARS", "OVERLAP",
        "PROSE_OVERLAP", "TOP_K", "BATCH_SIZE", "USE_AST", "SRAG_DB",
        "ANSI_OUT", "SYSTEM_PROMPT", "MCP_TIMEOUT", "MCP_PORT", "MCP_HOST",
    )
    # Only copy recognized values out of Bash. Never put keys in process arguments.
    script = r'''
        set -euo pipefail
        source "$1" >/dev/null
        shift
        for name in "$@"; do
            printf '%s\0' "${!name-}"
        done
    '''
    try:
        result = subprocess.run(
            ["bash", "-c", script, "silly-rag", str(path), *names],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit(f"Cannot load {path}. Check Bash availability and config syntax.") from None
    for name, value in zip(names, result.stdout.decode().split("\0")[:-1], strict=True):
        if value:
            settings[name] = value
        else:
            settings.pop(name, None)
    return settings


def resolve_api_settings(args, settings: dict[str, str]) -> None:
    """Bind credentials to the configured endpoint unless explicitly overridden."""
    chat_url = settings.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
    args.base_url = args.base_url or chat_url
    if args.api_key is None:
        args.api_key = (settings.get("OPENAI_API_KEY", "")
                        if args.base_url.rstrip("/") == chat_url.rstrip("/") else "")

    embed_url = settings.get("EMBED_BASE_URL", args.base_url)
    args.embed_base_url = args.embed_base_url or embed_url
    if args.embed_api_key is None:
        args.embed_api_key = ""
        if args.embed_base_url.rstrip("/") == embed_url.rstrip("/"):
            args.embed_api_key = settings.get("EMBED_API_KEY", "")
        if not args.embed_api_key and args.embed_base_url.rstrip("/") == args.base_url.rstrip("/"):
            args.embed_api_key = args.api_key
