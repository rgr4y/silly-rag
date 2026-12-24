# Progress

## 2026-12-23 — Batches A+B benchmarked, Batch C (path rules, exclusions, eval)

**Outcome**
- Branch `feat/incremental-retrieval`. 568a6e1 commits Batches A+B: incremental reconcile, embedding-space checks, Qwen3 query instruction, `--max-per-file`/`--diverse`, `explain`.
- Batch C adds query-time `--only GLOB` and `--boost GLOB=DELTA` (config `PATH_BOOST`), index-time `--exclude GLOB` (config `EXCLUDE`) and `srag eval QUESTIONS.json [--json]`. Results now carry `similarity` (raw cosine) next to `score` (ranking value).
- Fixed: multi-segment `SKIP_DIRS` entries (`public/build`, `bootstrap/cache`) never matched, because the check compared single path parts. The next index of an affected repository prunes those chunks.

**Verification**
- `python3 -m unittest discover -s tests`: 52 passed. With NumPy blocked: 52 passed, 1 skipped. `ruff check .` and `git diff --check` are clean.
- Chonk (RTX 2080) on notarydash-v2 @83b8bb302, 29,763 chunks, Qwen3-Embedding-0.6B, 12 code-lookup questions. Measured with `srag eval` on a copy of the 568a6e1 index. Harness: `~/workspace/embed-bench/bench_eval.py`; results in `results/eval-batch-c/`.

  | Settings | File MRR | hit@1 | hit@5 | in top 12 |
  |---|---|---|---|---|
  | none | 0.398 | 2 | 10 | 10 |
  | `--diverse` | 0.398 | 2 | 10 | 12 |
  | docs/tests −0.02 | 0.484 | 3 | 11 | 11 |
  | docs/tests −0.05 | 0.556 | 4 | 11 | 11 |
  | docs/tests −0.1 | 0.674 | 5 | 12 | 12 |
  | docs/tests −0.2, or `--only` app/config/resources/js | 0.736 | 6 | 12 | 12 |

- The full A+B reindex (`bench_branch.py`, results in `results/branch-568a6e1/`) reproduced the old snapshot's chunks and tokens exactly. A repeat run had nothing to embed. `Store.similar` takes about 210 ms median with NumPy and 7.1 s in pure Python. The old 3.0.1 `srag` measured 2.3 s. The query metrics in that report applied the Qwen instruction twice. The script is fixed, and the `srag eval` numbers above supersede those metrics.
- `--exclude 'public/js/filament/*'` on the index copy removed 4,405 chunks (15%) with no embedding calls. Retrieval metrics were unchanged.

**Follow-up**
- All 12 questions target code. Before shipping a default `PATH_BOOST`, add questions whose answers live in `docs/` and measure the regression.
- FTS5 + reciprocal rank fusion remain unproven. The evidence so far is one lexical miss ("what 2fa methods work?"). Measure it with `srag eval` before building it.
- The active `~/.local/srag` collection has not been reindexed or changed.

## 2026-12-23 — MCP HTTP transport and startup banner (3.1.0)

**Outcome**
- Branch `feat/mcp-http`. `srag mcp` writes `silly-rag <version> · MCP on stdio|listening on http://host:port/mcp · collection '<name>'` to stderr on startup.
- New opt-in stateless Streamable HTTP transport: `srag mcp [collection] --port N [--host H]`, or `MCP_PORT`/`MCP_HOST` in config.env. `--stdio` overrides a configured port. Port 0 picks a free port. JSON responses only (no SSE). Notifications get 202, GET/DELETE get 405, batches 400, non-local `Origin` 403. No auth, binds 127.0.0.1 by default.
- MCP handling refactored into one `handle(req)` shared by both transports. `initialize` now echoes the client's protocol version when supported (2024-11-05 … 2025-11-25) instead of always 2024-11-05. `ping` now returns `{}`; it previously sent no response.
- Version 3.0.2 → 3.1.0.

**Verification**
- `python3 -m unittest discover -s tests`: 55 passed (new `tests/test_mcp.py`: stdio banner/ping, HTTP initialize/notification/tools/call/Origin/405, port-in-use error). `ruff check .` and `git diff --check` clean.
- CLI smoke test: `--port 0` banner, stdio initialize, bad `MCP_PORT` error.
- Not tested against a real MCP client (Claude Code `--transport http`).
- Makefile: `install` now runs `install-bash` (previous behavior) and `install-py` (`$(PYTHON) -m pip install --upgrade ".[fast]"`, `PYTHON ?= python3`). `make bump [PART=patch|minor|major]` runs `scripts/bump_version.py`, which updates both version strings and fails if they disagree. Bump tested on a copy (patch/minor/major/invalid); `install-py` tested into a temp venv. The live `~/.local/bin/srag` was not reinstalled. `scripts/` is not in the wheel.

## 2026-12-23 — Qwen3 8B comparison, doc-question check, OpenRouter provider pinning

**Outcome**
- `EMBED_PROVIDER` / `--embed-provider` pins OpenRouter embeddings to one provider: `provider.only=[slug]`, `allow_fallbacks=false` and `data_collection=deny`. The slug becomes part of the collection's space, so a provider change needs a new collection. Chat requests are never pinned.
- Why the pin matters: OpenRouter serves `qwen/qwen3-embedding-8b` from PrimeIntellect (bf16), Nebius (bf16), DeepInfra (unknown) and SiliconFlow (fp8).

**Verification**
- 58 tests pass. `ruff check .` and `git diff --check` are clean.
- Live check from Chonk with openai 3.76: a `nebius` pin is answered by Nebius and a `deepinfra` pin by DeepInfra. An unknown slug returns 404 with no fallback.
- 8B on a 6,004-chunk sample, Chonk `results/qwen8b-*/`. The sample is the 12 targets, the 0.6B top-40 competitor files, the targets' sibling directories and a stratified fill. On it, 0.6B reproduces its full-index ranks exactly.

  | Code questions, file MRR | 0.6B | 8B Q6_K local | 8B OpenRouter |
  |---|---|---|---|
  | No path rules | 0.398 | 0.489 | 0.531 |
  | docs/tests −0.1 | 0.674 | 0.743 | 0.750 |
  | Source only | 0.736 | 0.861 | 0.861 |

- Embedding throughput: OpenRouter about 18 chunks/s; local Q6_K on the RTX 2080 5–17 chunks/s at about 7 GiB VRAM. A full index is about 8M tokens, roughly $0.08.
- Nine doc-answer questions (Chonk `data/repo_doc_questions.json`, `results/docq/`), 0.6B on the full index:

  | Demotion | Doc MRR | Code MRR |
  |---|---|---|
  | None | 0.510 | 0.398 |
  | −0.05 | 0.441 | 0.556 |
  | −0.1 | 0.327 | 0.674 |

  A global `PATH_BOOST` trades doc answers for code answers. The sample lacks 6 of the 9 doc targets, so 8B doc quality is unmeasured.
- Cleanup: deleted the 8B GGUF and the llama.cpp image from Chonk. The 0.6B, mixedbread, nomic and perplexity models remain.

**Follow-up**
- Prefer scoping per query over a global demotion. Let MCP `search` and `ask` accept optional `only` and `boost` arguments, so the calling agent chooses code or docs per question.
- Judge 8B on doc questions with a full OpenRouter index: `EMBED_PROVIDER=nebius`, a new collection, a temporary DB.

## 2026-12-23 — Full 8B index, query strategies, dual Qwen3 instructions

**Outcome**
- Qwen3 Embedding queries now send two instructed inputs (source code, documentation) in one embedding request. `similar` accepts several query vectors and ranks each chunk by its best cosine. No reindex; collections and the packed format are unchanged. Other models still send the raw query.
- `EMBED_CONCURRENCY` (previous commit) made a full OpenRouter 8B index practical: PrimeIntellect, concurrency 4, batch 32, 25,358 chunks.

**Verification**
- Full 8B index on Chonk (`indexes/or8b-pi.db`, `results/strategies-or8b-pi/`), 12 code + 9 doc questions, file MRR:

  | Strategy | All 21 | Code | Docs |
  |---|---|---|---|
  | Generic instruction | 0.620 | — | — |
  | Code instruction | 0.665 | — | — |
  | max(code, docs) instructions | 0.663 | 0.611 | 0.733 |
  | Demote docs/tests −0.05 | 0.666 | — | — |
  | Demote docs/tests −0.1 | 0.680 | — | 0.601 |

  Dual instructions match the best single instruction overall without the doc-answer loss that demotion causes. Per-intent quotas gained nothing. 0.6B (`results/strategies-local06b/`): generic 0.446, dual 0.477 (docs 0.510 → 0.583, code flat).
- Caveat: 21 questions; one question moves MRR by about 0.05.
- 63 tests pass, also with NumPy blocked (1 skip). `ruff check .` and `git diff --check` are clean.

## 2026-12-24 — Stranded retrieval commits brought to main (3.2.0)

**Outcome**
- Branch `feat/stranded-retrieval` cherry-picks e8e19ac, fcd42e8, 705281a and 23cf3cf. They were pushed to `feat/incremental-retrieval` but PR #1 merged without them, so 3.1.0 lacks provider pinning, MCP scoping, concurrent embedding and the dual Qwen3 query instructions.
- MCP `only`/`boost` now live in the shared `call_tool`, so they work over stdio and HTTP. Each call gets its own copy of the settings, so concurrent HTTP requests do not affect each other's scope.
- Version 3.1.0 → 3.2.0. Not tagged or released.

**Index compatibility**
- No rebuild with unchanged settings. The schema, packed vectors, document text and default space (`raw-v1`) are the same. Qwen3 rankings change because only the query side changed.
- Setting, changing or removing `EMBED_PROVIDER` needs a new collection. 3.1.0 ignores that variable, so a leftover value makes every search fail with "Embedding mismatch" after the upgrade.
- nd-dev64, where the bot's srag 3.1.0 container runs, is in that state (checked read-only 2026-12-24): `EMBED_PROVIDER` defaults to `primeintellect`, but the `notarydash-v2` collection (qwen3-embedding-8b, 4096 dimensions) is `raw-v1`. Clear the setting before upgrading to keep the index, or build a new collection to pin the provider.

**Verification**
- `python -m unittest discover -s tests`: 66 passed; with NumPy blocked, 66 passed, 1 skipped. `ruff check .` (0.14.2) and `git diff --check` are clean.
- Indexed two files with v3.1.0 into a temporary DB against a fake embedding server. This branch re-indexed with nothing to embed, left every row identical, and searched it. A fresh index with `EMBED_CONCURRENCY=4` stored identical rows.
- No live embedding service or live index was used. The benchmark figures in the entries above were not re-run.
