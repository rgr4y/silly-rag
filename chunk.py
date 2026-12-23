"""AST-aware code chunking with regex and prose fallbacks.

Strategy:
  - tree-sitter via tree-sitter-language-pack for real AST chunking.
    cAST algorithm: recursively split oversized nodes, greedy-merge siblings.
  - Per-chunk metadata header (file/lang/symbol/lines).
  - Vue SFCs split by <template>/<script>/<style>.
  - Markdown/text/PDF: prose splitter on heading/blank-line boundaries.
  - Fallback: language-aware regex separators -> hard char split.
"""

from __future__ import annotations

from collections import Counter
import fnmatch
import os
import pathlib
import stat
import re
import subprocess
import sys

# -- ext -> tree-sitter grammar name --
EXT_LANG = {
    ".py": "python", ".rs": "rust",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx",
    ".php": "php", ".go": "go", ".rb": "ruby",
    ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".swift": "swift", ".java": "java", ".kt": "kotlin", ".cs": "c_sharp",
}
PROSE_EXTS = {".md", ".txt", ".pdf", ".rst"}

SYMBOL_TYPES = {
    "function_definition", "function_declaration", "method_definition",
    "method_declaration", "class_definition", "class_declaration",
    "function_item", "impl_item", "trait_item", "mod_item",
    "struct_item", "enum_item", "interface_declaration",
    "function", "arrow_function", "function_expression",
    "type_alias_declaration", "namespace_declaration",
}
NAME_CHILDREN = (
    "name", "identifier", "type_identifier", "field_identifier",
    "property_identifier", "scoped_identifier",
)

LANG_SEPS = {
    "python":     ["\nclass ", "\ndef ", "\n\tdef ", "\n    def ", "\nasync def ", "\n\n", "\n", " "],
    "javascript": ["\nfunction ", "\nclass ", "\nexport ", "\nconst ", "\nlet ", "\nvar ", "\n\n", "\n", " "],
    "typescript": ["\nfunction ", "\nclass ", "\ninterface ", "\ntype ", "\nexport ", "\nconst ", "\n\n", "\n", " "],
    "tsx":        ["\nfunction ", "\nclass ", "\nexport ", "\nconst ", "\n\n", "\n", " "],
    "php":        ["\nclass ", "\nfunction ", "\npublic function ", "\nprotected function ",
                   "\nprivate function ", "\nstatic function ", "\nnamespace ", "\n\n", "\n", " "],
    "rust":       ["\nfn ", "\npub fn ", "\nimpl ", "\nstruct ", "\nenum ", "\ntrait ", "\nmod ", "\n\n", "\n", " "],
    "go":         ["\nfunc ", "\ntype ", "\nvar ", "\nconst ", "\n\n", "\n", " "],
    "ruby":       ["\nclass ", "\nmodule ", "\ndef ", "\n\n", "\n", " "],
    "c":          ["\n}\n", "\nstatic ", "\nint ", "\nvoid ", "\nstruct ", "\n\n", "\n", " "],
    "cpp":        ["\n}\n", "\nclass ", "\nstruct ", "\nnamespace ", "\ntemplate ", "\n\n", "\n", " "],
    "swift":      ["\nfunc ", "\nclass ", "\nstruct ", "\nenum ", "\nprotocol ", "\nextension ", "\n\n", "\n", " "],
    "java":       ["\nclass ", "\ninterface ", "\npublic ", "\nprivate ", "\nprotected ", "\n\n", "\n", " "],
    "kotlin":     ["\nfun ", "\nclass ", "\nobject ", "\ninterface ", "\n\n", "\n", " "],
    "c_sharp":    ["\nclass ", "\ninterface ", "\nnamespace ", "\npublic ", "\nprivate ", "\n\n", "\n", " "],
}
PROSE_SEPS = ["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " "]

SKIP_DIRS = {
    ".git", "node_modules", "vendor", ".adalflow", "venv", ".venv",
    "dist", "build", "storage", "bootstrap/cache", "__pycache__",
    ".next", ".nuxt", "target", "out", "coverage", ".pytest_cache",
    ".mypy_cache", ".tox", "bower_components", "public/build",
    ".cache", ".parcel-cache", ".turbo",
}
SKIP_NAMES = {
    "package-lock.json", "yarn.lock", "composer.lock", "pnpm-lock.yaml",
    "Cargo.lock", "poetry.lock", "Pipfile.lock", "go.sum",
    ".rag-chunks.db", ".DS_Store",
}

SFC_BLOCK = re.compile(
    r"<(template|script|style)([^>]*)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)

# -- tree-sitter setup (lazy) --
_parser_cache: dict = {}
_ts_available: bool | None = None


def _ensure_ts() -> bool:
    global _ts_available
    if _ts_available is not None:
        return _ts_available
    try:
        from tree_sitter_language_pack import get_parser as _gp  # noqa: F401
        _ts_available = True
    except Exception as e:
        print(f"  tree-sitter unavailable ({e}); using regex fallback", file=sys.stderr)
        _ts_available = False
    return _ts_available


def _get_parser(lang: str):
    if lang in _parser_cache:
        return _parser_cache[lang]
    try:
        from tree_sitter_language_pack import get_parser
        p = get_parser(lang)
    except Exception:
        p = None
    _parser_cache[lang] = p
    return p


# -- cAST: recursive split + greedy merge --
def _cast_split(node, budget: int) -> list[tuple[int, int]]:
    size = node.end_byte - node.start_byte
    if size <= budget:
        return [(node.start_byte, node.end_byte)]
    children = list(node.children)
    if not children:
        out, s = [], node.start_byte
        while s < node.end_byte:
            out.append((s, min(s + budget, node.end_byte)))
            s += budget
        return out
    spans: list[tuple[int, int]] = []
    b_start = b_end = None
    for child in children:
        csize = child.end_byte - child.start_byte
        if csize > budget:
            if b_start is not None:
                spans.append((b_start, b_end))
                b_start = None
            spans.extend(_cast_split(child, budget))
            continue
        if b_start is None:
            b_start, b_end = child.start_byte, child.end_byte
        elif (child.end_byte - b_start) <= budget:
            b_end = child.end_byte
        else:
            spans.append((b_start, b_end))
            b_start, b_end = child.start_byte, child.end_byte
    if b_start is not None:
        spans.append((b_start, b_end))
    return spans


def _node_name(node, src: bytes) -> str | None:
    for ch in node.children:
        if ch.type in NAME_CHILDREN:
            return src[ch.start_byte:ch.end_byte].decode("utf-8", errors="replace").strip()
    for ch in node.children:
        if "identifier" in ch.type or ch.type == "name":
            return src[ch.start_byte:ch.end_byte].decode("utf-8", errors="replace").strip()
    return None


def _symbol_path_at(root, src: bytes, byte_offset: int) -> str:
    parts, cur = [], root
    while True:
        next_node = None
        for ch in cur.children:
            if ch.start_byte <= byte_offset < ch.end_byte:
                next_node = ch
                break
        if next_node is None:
            break
        if next_node.type in SYMBOL_TYPES:
            n = _node_name(next_node, src)
            if n:
                parts.append(n)
        cur = next_node
    return ".".join(parts)


def _line_of(src: bytes, offset: int) -> int:
    return src[:offset].count(b"\n") + 1


# -- recursive separator split (LangChain-style) --
def _recursive_split(text: str, seps: list[str], budget: int, overlap: int = 0) -> list[str]:
    if len(text) <= budget:
        return [text]
    if not seps:
        out, s = [], 0
        while s < len(text):
            out.append(text[s:s + budget])
            s += budget - overlap if overlap else budget
        return out
    sep, rest = seps[0], seps[1:]
    if not sep or sep not in text:
        return _recursive_split(text, rest, budget, overlap)
    pieces = text.split(sep)
    rejoined = [pieces[0]] + [sep + p for p in pieces[1:]]
    out: list[str] = []
    buf = ""
    for piece in rejoined:
        if len(piece) > budget:
            if buf:
                out.append(buf)
                buf = ""
            out.extend(_recursive_split(piece, rest, budget, overlap))
            continue
        if len(buf) + len(piece) <= budget:
            buf += piece
        else:
            out.append(buf)
            buf = buf[-overlap:] + piece if overlap and len(buf) > overlap else piece
    if buf:
        out.append(buf)
    return out


# -- chunk header + id --
def _header(rel: str, lang: str, symbol: str, start_line: int, end_line: int) -> str:
    sym = f"# symbol: {symbol}\n" if symbol else ""
    return f"# file: {rel}\n# lang: {lang}\n{sym}# lines: {start_line}-{end_line}\n\n"


def _chunk_id(rel: str, start_line: int, end_line: int) -> str:
    return f"{rel}#L{start_line}-L{end_line}"


# -- chunk strategies --
def chunk_with_ast(text: str, lang: str, rel: str, budget: int) -> list[tuple[str, str]]:
    parser = _get_parser(lang) if _ensure_ts() else None
    if parser is None:
        return chunk_with_regex(text, lang, rel, budget)
    src = text.encode("utf-8", errors="replace")
    try:
        tree = parser.parse(src)
    except Exception:
        return chunk_with_regex(text, lang, rel, budget)
    if tree.root_node.has_error and len(tree.root_node.children) <= 1:
        return chunk_with_regex(text, lang, rel, budget)

    spans = _cast_split(tree.root_node, budget)
    out = []
    for s, e in spans:
        body = src[s:e].decode("utf-8", errors="replace")
        if not body.strip():
            continue
        sline = _line_of(src, s)
        eline = _line_of(src, e - 1 if e > s else s)
        sym = _symbol_path_at(tree.root_node, src, s)
        cid = _chunk_id(rel, sline, eline)
        out.append((cid, _header(rel, lang, sym, sline, eline) + body))
    return out


def chunk_with_regex(text: str, lang: str, rel: str, budget: int) -> list[tuple[str, str]]:
    seps = LANG_SEPS.get(lang, PROSE_SEPS)
    pieces = _recursive_split(text, seps, budget)
    out, line = [], 1
    for p in pieces:
        if not p.strip():
            line += p.count("\n")
            continue
        sline = line
        line += p.count("\n")
        eline = max(sline, line - 1)
        out.append((_chunk_id(rel, sline, eline), _header(rel, lang, "", sline, eline) + p))
    return out


def chunk_prose(text: str, rel: str, ext: str, budget: int, overlap: int) -> list[tuple[str, str]]:
    pieces = _recursive_split(text, PROSE_SEPS, budget, overlap=overlap)
    lang = "markdown" if ext == ".md" else "text"
    out, line = [], 1
    for p in pieces:
        if not p.strip():
            line += p.count("\n")
            continue
        sline = line
        line += p.count("\n")
        eline = max(sline, line - 1)
        out.append((_chunk_id(rel, sline, eline), _header(rel, lang, "", sline, eline) + p))
    return out


def chunk_vue(text: str, rel: str, budget: int) -> list[tuple[str, str]]:
    blocks = list(SFC_BLOCK.finditer(text))
    if not blocks:
        return chunk_prose(text, rel, ".txt", budget, 0)
    out = []
    for m in blocks:
        kind = m.group(1).lower()
        attrs = m.group(2) or ""
        body = m.group(3)
        sline = text[:m.start()].count("\n") + 1
        if kind == "script":
            sub_lang = "typescript" if ('lang="ts"' in attrs or "lang='ts'" in attrs) else "javascript"
            sub = chunk_with_ast(body, sub_lang, rel, budget) if _ensure_ts() else chunk_with_regex(body, sub_lang, rel, budget)
        elif kind == "template":
            sub = chunk_with_regex(body, "tsx", rel, budget)
        else:
            sub = []
            for p in _recursive_split(body, PROSE_SEPS, budget):
                if not p.strip():
                    continue
                sub.append((_chunk_id(rel, sline, sline),
                            _header(rel, f"vue/{kind}", "", sline, sline) + p))
        for cid, content in sub:
            content2 = re.sub(r"^# lang: .*$", f"# lang: vue/{kind}", content, count=1, flags=re.M)
            out.append((cid + f"@{kind}", content2))
    return out


# -- PDF extraction (delegates to silly_rag.pdf) --
def _extract_pdf(pdf_path: pathlib.Path, repo: pathlib.Path) -> str | None:
    from silly_rag.pdf import extract_text
    try:
        return extract_text(pdf_path)
    except Exception as exc:
        print(f"  warn: pdf extract failed for {pdf_path.relative_to(repo)} ({exc})", file=sys.stderr)
        return None


# -- enumerate files --
class ScanError(Exception):
    """A partial file listing must not become an authoritative index."""


def list_files(repo: pathlib.Path) -> list[pathlib.Path]:
    if not repo.is_dir():
        raise ScanError("Repository directory unavailable. Previous index preserved.")
    if (repo / ".git").exists():
        try:
            out = subprocess.run(
                ["git", "-C", str(repo), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                capture_output=True, check=True, timeout=30)
            files = [repo / os.fsdecode(p) for p in out.stdout.split(b"\0") if p]
            print(f"  git ls-files: {len(files)} tracked/untracked", file=sys.stderr)
            return files
        except (OSError, subprocess.SubprocessError) as exc:
            raise ScanError("Git file listing failed. Previous index preserved.") from exc

    def fail(error):
        raise ScanError("Directory traversal failed. Previous index preserved.") from error

    files = []
    for root, dirs, names in os.walk(repo, onerror=fail):
        dirs[:] = [name for name in dirs if name not in SKIP_DIRS]
        files.extend(pathlib.Path(root) / name for name in names)
    return files


def _skip_dir(rel: str) -> bool:
    # Entries such as public/build span several path segments.
    path = "/" + pathlib.PurePath(rel).parent.as_posix() + "/"
    return any(f"/{name}/" in path for name in SKIP_DIRS)


def _unique_chunk_ids(chunks: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Keep the last occurrence at the ID retained by legacy INSERT OR REPLACE."""
    remaining = Counter(key for key, _ in chunks)
    result = []
    for key, content in chunks:
        remaining[key] -= 1
        if remaining[key]:
            key = f"{key}~{remaining[key] + 1}"
        result.append((key, content))
    return result


# -- main chunking entry point --
def chunk_repo(
    repo: pathlib.Path,
    exts: set[str],
    budget: int,
    prose_overlap: int,
    use_ast: bool,
    verbose: int = 0,
    exclude: tuple[str, ...] | list[str] = (),
) -> list[tuple[str, str]]:
    """Chunk every selected file. Paths matching an exclude glob (fnmatch, * spans /) are skipped."""
    if use_ast:
        _ensure_ts()

    files = list_files(repo)
    all_chunks: list[tuple[str, str]] = []
    nf = ast_n = regex_n = prose_n = 0
    skipped: list[tuple[str, str]] = []
    excluded = 0

    for p in files:
        suffix = p.suffix.lower()
        if suffix not in exts:
            continue
        if p.name in SKIP_NAMES:
            continue
        rel = str(p.relative_to(repo))
        if _skip_dir(rel):
            continue
        if any(fnmatch.fnmatchcase(pathlib.PurePath(rel).as_posix(), glob) for glob in exclude):
            excluded += 1
            continue
        try:
            info = p.stat()
        except FileNotFoundError:
            # Git still lists tracked paths removed from the working tree.
            if (repo / ".git").exists() and repo.is_dir() and not p.is_symlink():
                continue
            raise ScanError(f"File disappeared during scan: {rel}")
        except OSError as exc:
            raise ScanError(f"Cannot inspect {rel}. Previous index preserved.") from exc
        if not stat.S_ISREG(info.st_mode):
            continue
        if info.st_size > 1_000_000:
            skipped.append((rel, ">1MB"))
            continue
        try:
            text = _extract_pdf(p, repo) if suffix == ".pdf" else p.read_text(errors="ignore")
        except Exception as exc:
            raise ScanError(f"Cannot read {rel}. Previous index preserved.") from exc
        if text is None:
            raise ScanError(f"Cannot extract {rel}. Previous index preserved.")
        if not text.strip():
            skipped.append((rel, "empty/no text"))
            continue

        if suffix == ".vue":
            chunks = chunk_vue(text, rel, budget)
            method = "vue"
            regex_n += 1
        elif suffix in PROSE_EXTS:
            chunks = chunk_prose(text, rel, suffix, budget, prose_overlap)
            method = "prose"
            prose_n += 1
        elif suffix in EXT_LANG:
            lang = EXT_LANG[suffix]
            if use_ast and _ensure_ts() and _get_parser(lang) is not None:
                chunks = chunk_with_ast(text, lang, rel, budget)
                method = "ast"
                ast_n += 1
            else:
                chunks = chunk_with_regex(text, lang, rel, budget)
                method = "regex"
                regex_n += 1
        else:
            chunks = chunk_prose(text, rel, suffix, budget, prose_overlap)
            method = "prose"
            prose_n += 1

        chunks = _unique_chunk_ids(chunks)
        nf += 1
        all_chunks.extend(chunks)

        if verbose >= 1:
            print(f"  {rel}  ({method}, {len(chunks)} chunks)", file=sys.stderr)
        if verbose >= 2:
            for cid, _ in chunks:
                print(f"    {cid}", file=sys.stderr)
        if verbose >= 3:
            for cid, content in chunks:
                print(f"    --- {cid} ---", file=sys.stderr)
                preview = content[:200].replace("\n", "\\n")
                print(f"    {preview}{'...' if len(content) > 200 else ''}", file=sys.stderr)

    if excluded:
        print(f"  excluded {excluded} file(s) by pattern", file=sys.stderr)
    print(f"chunked {nf} files -> {len(all_chunks)} chunks "
          f"(ast: {ast_n}, regex: {regex_n}, prose: {prose_n})", file=sys.stderr)
    if skipped:
        print(f"  skipped {len(skipped)} file(s):", file=sys.stderr)
        for rel, reason in skipped:
            print(f"    {rel} ({reason})", file=sys.stderr)
    return all_chunks
