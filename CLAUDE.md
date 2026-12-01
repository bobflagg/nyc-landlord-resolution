# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`nlr` is a precision-first record-linkage engine (Splink / Fellegi-Sunter on DuckDB) that resolves NYC HPD owner contacts into landlord entities. It fixes *false splits* in JustFix's Who Owns What (WoW) portfolios. It answers "who operates this?", not "who owns this?". Keep that framing in docs and claims. A false merge (naming the wrong landlord) is costlier than a missed one, so changes should favor precision over recall.

## Commands

```bash
uv sync
cp .env.example .env                      # PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD
uv run pytest                             # all tests
uv run pytest tests/test_gates.py::test_name   # single test
uv run python -m nlr.eval.run_eval        # fit + threshold sweep + score vs gold set
uv run python -m nlr.eval.run_full        # full-population run + precision guard + export
uv run python -m nlr.snapshot data        # Postgres -> data/*.parquet (run once)
NLR_SNAPSHOT=data uv run python -m nlr.eval.run_eval   # same eval, offline on DuckDB
```

Requires Python >= 3.13. A full-population run takes ~1-2 min. There is no linter config.

## Architecture

Data flow: `db.py` connection -> `splink_source.extract` -> train on a stratified slice -> predict on the full population -> `cluster_gated` -> optional `feedback_merge`. `resolve.py` orchestrates this; `splink_source.py` holds nearly all the logic.

- **Two backends, one SQL.** `EXTRACT_SQL` and the degree queries are written in Postgres. `_duckdb_sql` rewrites a few function spellings at read time, so edit the Postgres form only and keep it translatable. `db.default_conn()` picks DuckDB when `NLR_SNAPSHOT` is set.
- **Grain** is one row per distinct (kind, name, raw business address) identity, with `bbls` aggregated. Only owner roles are kept (agents and managers are excluded). Only `contact_kind == "person"` rows are resolved.
- **Train on a slice, predict on everything.** The stratified slice (`_stratified_train`) avoids Splink's low-lambda trap, where a huge, mostly unique population makes the model under-merge. The model is saved to JSON and loaded onto a linker over the full population. Term-frequency adjustments recompute over the full set.
- **Blocking is a single rule: `last_name` + `first_initial`.** Don't re-add an address-only blocking rule. It fused 2,044 clusters of different people (the history is in the `_settings` comment).
- **Precision gates**, applied in order:
  1. `_mask_aggregators` blanks the address columns where the address degree is above the cutoff (`aggregator_degree`, default 25; `mask_hubs=False` disables it). Precision was validated only at the default.
  2. `cluster_gated` applies the first-name veto (`gamma_first_name == 0`) and the common-name veto (more than 15 identities for the surname and initial, with differing addresses).
  3. `feedback_merge` merges clusters that share a corporation. It requires a corp degree of at most 25 (a corp with no degree record is excluded), a rare name, and a first-name similarity of at least 0.7.
- **`capture=True`** records every accepted or rejected decision into `Resolution.trace` without changing the clusters. When `feedback=False`, the `feedback` and `feedback_sources` trace keys are never set.
- `cluster_id` is a union-find root `unique_id`. It is only meaningful within one run, and EM is stochastic, so don't persist `owner_id`s.
- Consumers must normalize names with `nlr.normalize_name` before looking up `(name, bbl)` in `owner_index`.

## Evaluation

`src/nlr/eval/` scores against `gold_set.csv` (105 hand-adjudicated records) and the WoW-frame set `frame_gold.jsonl`, with `frame_gold.manifest.json` as its checksum. The clustering threshold (0.999) was calibrated on the gold set, so its precision of ~0.996 is a development-set figure, not an out-of-sample result. The frame evaluation (`frame_impact.py`, `docs/false-split-impact-metric.md`) measures how often added links are right on top of WoW. The README and docs use precision framing, so keep claims consistent with it.

## Repo notes

- `.env` holds database credentials and is untracked. `data/` holds the local parquet snapshot.
- `docs/` is published as GitHub Pages (landing page plus the Antonelli map).
- Untracked at the time of writing: `ignore-this-directory/`, `.mcp.json`, `src/nlr/scv.html` and `src/nlr/Training-the-Model.ipynb`.
