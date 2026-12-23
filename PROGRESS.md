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
