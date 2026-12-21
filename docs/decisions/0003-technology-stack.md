# 0003: Technology stack: best-in-class tools, chosen and recorded

- **Status:** proposed (owner request 2026-11-29: "I should not hear from someone why did I not use tool A, which is
  more powerful and stable"). The upgrades need blocker **B3** (approval to download packages) to be lifted.
- **Changes to the reference:** none.
- **Landscape checked:** 2026-11-29. Versions come from the PyPI, npm and GitHub registries on that date.
  **Re-validated:** 2026-11-30 against the changed code base (§7). **Next review:** 2027-02-28 (quarterly).

## 1. Honest current state

The workbench works and is well tested, but most of it is **hand-written on the standard library**. A reviewer
asking "why didn't you use X?" would be right today:

| Area | Today | Size |
|---|---|---|
| Backend | `http.server.ThreadingHTTPServer`, hand-written routing and JSON, pure-Python maths, `sqlite3` | ~20k lines |
| Frontend | Build-free ES modules: hand-written store/router, charts, BEV canvas, 3D orbit view, point splatting, tables | ~15k lines |
| Data | Custom raw-binary tensors + `.idx.json` + JSON frames; sqlite for the evidence platform | |
| Tests | `unittest` with custom runners; a browser test page | |
| Lint, format, types | None enforced | |

**Why:** PROJECT_RULES forbids package downloads without owner approval, and approval (B3) has not been given.
Stdlib-only was the only way to deliver something that runs. It was a constraint, not a preference.
`DEBUGGER_DESIGN.md` §2 and §11 already call React/TypeScript/FastAPI "a later, non-breaking upgrade". This
record makes that upgrade concrete.

## 2. Tool-selection policy (applies from now on)

1. **Best-in-class by default.** For every area, use the tool the field considers the leading choice: widely
   adopted, actively maintained (release within ~6 months), permissive licence (MIT, BSD, Apache, MPL), and a
   stable API.
2. **Stable over newest.** Tools in alpha, beta or `0.0.x` stay out of core paths. They may serve optional
   features (for example the Rerun export) when nothing stable does the job, and they are pinned there.
3. **Hand-written only where it is the better engineering choice.** That means safety-critical tools that must
   run anywhere without dependencies, and code shipped into the GT project (integration philosophy, BACKLOG).
   Each such case is listed in §4 with the reason.
4. **Every choice is recorded** here with the alternatives considered. Any "why not X?" goes into the register in
   §6, gets a written verdict, and is re-checked at the quarterly review.
5. **Pin exact versions** (lock files) and upgrade deliberately at the review, never by drift.

## 3. Decisions per area

Legend: **Adopt** = move to it (after B3). **Keep** = the current choice is right. **Optional** = complementary,
not core. **Watch** = re-evaluate at the next review.

### Python tooling
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **uv** (environments, lock, Python install) | 0.13.x | Adopt | pip + venv, Poetry, PDM. uv is the de facto standard: fastest, lock files, workspaces. Astral is being acquired by OpenAI (2026-03), which says the tools stay open source. Watch the governance |
| **ruff** (lint + format) | 0.17.x | Adopt | Black + flake8 + isort, which ruff replaces in one tool |
| **Pyrefly** (type check, pre-commit and CI) | 1.4.1 | **Adopted in T0** | pyright: the most established choice, but it needs Node.js (T3). Re-evaluate against Pyrefly once Node is in. mypy 2.x: mature but slower. **ty** (Astral): still 0.0.x beta, Watch |
| **pytest** + **hypothesis** | 9.2 / 6.x | Adopt | unittest (today). pytest is the standard; hypothesis adds property tests for geometry, matching and schema round-trips. Existing unittest tests run under pytest unchanged |

### Backend
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **FastAPI** + **Pydantic v2** + **uvicorn** | 0.165 / 2.14 / 0.55 | Adopt | Litestar 2.x (excellent, smaller ecosystem; v3 not shipped). Flask (no typed models or async). granian (fast Rust server, Watch). FastAPI gives typed request/response models generated from `schemas/`, OpenAPI docs and a typed client for the frontend |
| **numpy** for analyses | current | Adopt | Pure-Python maths (today). Vectorised matching, geometry and statistics |

### Data and storage
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **Apache Arrow / Parquet** for tabular bundle data (detections, queries, GT, per-frame stats) | pyarrow 26 | Adopt | JSON frames (today). Columnar, typed, compressed, readable by DuckDB, Polars, pandas and the browser (Arrow JS) |
| **DuckDB** for the evidence platform and cross-run queries | 2.0.x LTS | Adopt | sqlite (today), Postgres (needs a server). DuckDB does analytical SQL straight over Parquet. 2.0 is the LTS line but breaks the storage format, so only Parquet is persisted and `.duckdb` files are treated as caches |
| **Polars** for data frames | 2.x | Adopt | pandas. Polars 2.0 (2026-10) has breaking changes: start directly on 2.x and do not rely on row order in lazy queries |
| **safetensors format** for dense tensors | 0.8 | Adopt | Custom `.bin` + `.idx.json` (today; the same idea). The safetensors file is a JSON header plus little-endian buffers, so the capture can **write it with the stdlib** (no new dependency in the model environment). The browser reads it with one `fetch` plus TypedArrays, and torch/numpy open it natively |
| **Zarr v3** for large chunked tensors (feature maps, full-level captures) | 3.4 | Adopt (for `full` level only) | HDF5 (no browser access, single-writer). Zarr gives chunked random access to ROIs |
| Lance / LanceDB | 14 / 0.41 | Watch | For embedding search over queries (W20 population search) if DuckDB is not enough |

### Frontend
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **TypeScript** (strict) | 7.0 | Adopt | JSDoc + `checkJs`. TS 7 is the native, 10x faster compiler. Some tools need its API, which comes in 7.1; use TS 7 for `tsc --noEmit` |
| **React 19** | 19.3 | Adopt | Svelte 5 (excellent, smaller ecosystem for data-heavy UIs), Solid, Vue. React has the largest ecosystem for tables, 3D (react-three-fiber) and docking layouts, and is what most reviewers expect |
| **Vite 8** (Rolldown) | 8.4 | Adopt | webpack, Rspack. Vite is the standard; v8 bundles with Rolldown |
| **TanStack Query** (server state) + **Zustand** (UI state) | 5.x / 5.x | Adopt | Redux Toolkit (heavier), hand-written store (today) |
| **TanStack Table v9** (+ virtualisation) | 9.x | Adopt | AG Grid (commercial features), hand-written tables (today). v9 is a rewrite, so start on v9 |
| **Biome** (lint + format) | 2.6 | Adopt | ESLint 10 + Prettier (two tools, slower). **Oxlint** with type-aware rules (stable since 2026-07): Watch |
| **Vitest** + **Playwright** | 5.x / 1.65 | Adopt | Jest, Cypress. Playwright already drives the browser checks; Vitest replaces the hand-written test page |
| **Node.js LTS** | 26.x "Lithium" | Adopt | Bun 1.4 (fast, less standard for tooling) |

### Visualisation
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **three.js** (via react-three-fiber) for 3D scene, point clouds, boxes, camera frusta | r187 | Adopt | Hand-written orbit view and point splatting (today), Babylon.js |
| **deck.gl** for BEV layers (millions of points, boxes, heatmaps, error maps) | 9.4 | Adopt | Hand-written BEV canvas (today), regl (dormant) |
| **Apache ECharts 6** for charts (time series, histograms, scatter, heatmaps) | 6.1 | Adopt | Plotly.js 4 (heavier), Observable Plot (static), uPlot (fast but no release since 2025-03) |
| **Rerun** for synchronised multi-sensor, temporal 3D playback | 0.44 | **Optional**: export `.rrd` from bundles (W17) and optionally embed its web viewer | Foxglove: the app has been proprietary since 2.0 (2024); MCAP stays open, so an MCAP export is possible later. The open fork is Lichtblick. Rerun is the strongest open multi-sensor viewer but still 0.x alpha, so it stays optional and pinned. The domain views (FP backtrace, query lineage, sampling microscope) stay in our app: no generic viewer has them |
| Viser | 1.1 | Watch | Python-driven 3D web viewer; useful for quick scripts |

### ML introspection and experiment data
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **PyTorch forward hooks** (`register_forward_hook`) + the reference's `TRACE()` tracer | torch 2.x of the model env | **Keep** | torch.export/fx (needs a traceable graph; this model is stateful and temporal, with custom ops, flash-attn and aimet). **nnsight** (intervention API, beta): Watch for W19 what-if replay. Captum (low activity): only for attribution baselines, optional. Hooks are the documented, zero-dependency, read-only primitive and they ship inside the integration patch |
| **MLflow 3** (read Azure ML run history and metrics) | 3.18 | Adopt as a **reader** | W&B (proprietary server, CoreWeave). Azure ML is MLflow-native, so read what is already logged; do not add a second tracking system |
| **FiftyOne** for dataset-level error discovery (backlog item 10) | 1.22 | Optional | Building it ourselves. FiftyOne handles 3D detections, tracks and evaluation patches. Export bundles to it rather than re-implement its dataset browsing |
| Cleanlab | 2.9 | Watch | Label-error detection; low activity and licence to confirm before use |

### Local AI assistant
| Choice | Version | Verdict | Alternatives considered |
|---|---|---|---|
| **OpenAI-compatible HTTP endpoint** on localhost (today) | | **Keep** | It is server-agnostic, so any of the servers below plugs in |
| **llama.cpp server** as the default local server | v1.1 | Adopt (documented default) | Ollama 0.40 (easiest install, wraps llama.cpp), vLLM 0.34 (GPU throughput, for the model machine), LM Studio (proprietary app). llama.cpp has been MIT with a stable API since v1.0 (2026-11) |

## 4. Deliberately hand-written (and why that is the advanced choice)

| Component | Why stdlib | Rule |
|---|---|---|
| `tools/integrity/` | It guards the read-only reference and must run on any machine before anything is installed. Every dependency is attack surface for a safety tool | Stays stdlib |
| `tools/integration/make_patch.py` | Same as integrity; it produces patches and must not depend on the environment it is checking | Stays stdlib |
| `adapters/capture/` (ships into the GT project) | It may only use what the model environment already has (torch, numpy, h5py), so the integration patch adds **no dependency** to the project | Writes safetensors/Parquet only through libraries already in the model env, or through a stdlib writer for the simple safetensors format |
| Bundle **schema** (`schemas/`) | It is the contract between capture and workbench and must outlive any library choice | Versioned; Pydantic models are generated from it, not the other way round |

## 5. Migration plan (after B3)

Each step keeps the stdlib v1 running until the new version passes the **same** tests: the API contract tests and
the schema round-trips are the acceptance gate.

| Step | What | Packages to approve |
|---|---|---|
| T0 | Tooling: `pyproject.toml`, uv lock, ruff, Pyrefly, pytest + hypothesis in the pre-commit hook and CI. **Approved and done 2026-11-29** (see the T0 status below) | uv, ruff, Pyrefly (instead of pyright, see below), pytest, hypothesis |
| T1 | Backend on FastAPI + Pydantic, same HTTP API v1; numpy in analyses | fastapi, pydantic, uvicorn, numpy |
| T2 | Data: Parquet tables + safetensors tensors (schema 2.0, with a reader for 1.x bundles); DuckDB for the evidence platform; Polars in studies | pyarrow, duckdb, polars, safetensors, zarr |
| T3 | Frontend on Vite + React + TS, tab by tab behind the same API; three.js, deck.gl, ECharts, TanStack | Node.js LTS + the npm packages listed in §3 |
| T4 | Optional viewers and integrations: Rerun export/embed (W17), FiftyOne export, MLflow reader | rerun-sdk, fiftyone, mlflow |

### T0 status (2026-11-29)
- **In place:**
  - `pyproject.toml` with uv 0.13.10 and `uv.lock` (the Pyrefly settings are in `pyrefly.toml` since 2026-12-22);
  - ruff 0.17.6, pytest 9.2.0 and hypothesis 6.170.24 in the `dev` group;
  - `.python-version` pinned to 3.13;
  - per-suite `conftest.py` files;
  - one gate, `tools/dev/check.py`.
- **Tests:** all suites run under pytest unchanged. The stdlib `run_tests.py` runners still work.
- **Lint baseline:** 672 ruff findings. The pre-commit hook enforces a **ratchet**: a commit may not add findings to
  a file, and new files must be clean.
  - A bulk auto-fix was tried and reverted. Import sorting moved `helpers` (which sets `sys.path`) below the
    imports that need it, and the unused-`noqa` cleanup removed intent comments.
  - The cleanup is a separate, coordinated commit. Start with the 57 `B023` (closure over a loop variable)
    findings, which can be real bugs.
- **Formatting:** reported, not enforced. 169 files would change, so the reformat is a one-off commit made
  when no other session has uncommitted work.
- **First catch by hypothesis:** `make_patch.clean_target` accepted `C:/x`. That is relative for POSIX but on
  Windows `reference / "C:/x"` escapes the reference. Fixed, with tests.
- **Type checker: Pyrefly 1.4.1** (owner delegated the choice, 2026-11-29).
  - pyright needs a Node.js runtime, and Node belongs to T3.
  - Pyrefly is stable, a single binary, and PyTorch uses it.
  - Model-environment packages (torch, xtorch*, numpy, ...) are configured as ignored missing imports.
  - The 1,226 existing errors are recorded in `tools/dev/pyrefly-baseline.json`. Matching uses path, column and
    message, not line numbers, so ordinary edits do not trip it. Only **new** errors fail: in `check.py` and in
    the pre-commit hook (staged files only).
  - Pay the baseline down with `--prune-baseline`. Start with the `unbound-name` (8) and `bad-return` (4) errors,
    which are the likeliest real bugs.

## 6. "Why not X?" register

| Asked / considered | Verdict | Reason |
|---|---|---|
| Foxglove | Not core | App proprietary since 2.0; MCAP export possible; Rerun covers the open multi-sensor viewer role |
| Streamlit / Gradio / Panel for the UI | Rejected for the main app | Fine for prototypes. They cannot sustain linked selection across 15+ tabs, 3D, or large virtualised tables at interactive speed. Panel/Bokeh remain fine for notebooks |
| TensorBoard | Not adopted | Slow development, scalar-centric; Azure ML/MLflow already hold the training data |
| W&B | Not adopted | Proprietary server; would duplicate Azure ML |
| torch.export / torch.fx for capture | Rejected | The stateful temporal model with custom kernels does not export reliably; hooks observe the real eval path |
| HDF5 for bundles | Rejected for the browser path | No browser access, single writer; Zarr v3 / safetensors instead. h5py is still used to read the reference tracer output |
| ty, Oxlint, granian, Lance | Watch | Strong but either beta or not needed yet; re-checked each quarter |

New questions: add a row, give the verdict, and update §3 if the verdict changes a choice.

## 7. Re-validation 2026-11-30 (owner: "the codebase has changed a lot; is this evaluation still valid, and can we upgrade without affecting ongoing tasks?")

### 7.1 What changed since §1
- **Volume:** 11 commits since this record, plus about 1,700 uncommitted lines in 46 files from another session.
  Hand-written non-test code grew from ~35k to **~54k lines**: backend 21.8k, frontend 19.8k, adapters 12.5k.
- **Real data:** `adapters/loomy_direct` reads the reference's real Loomy test data. It does so with **hand-written
  stdlib decoders** for Parquet (Thrift compact, dictionary/RLE, v1/v2 pages), Snappy, LZF, PCD and the Delta log.
- **numpy** 2.5.5 became a runtime dependency (owner-approved; lidar frames went from about 3 s in pure Python).
  It has a stdlib fallback and an equivalence test. This is the first part of T1, and it sets the pattern for
  every later step.
- **In flight (uncommitted):**
  - W24 data cache and resources: content-addressed disk cache, LRU accountant, prefetcher, source adapters
    (remote ADLS planned), system memory through ctypes.
  - W27 training probe.
  - Player speed-ups, including a hand-written WebGL point renderer (`glPoints.js`), a frame buffer and playback.
  - numpy kernels.
- **Remote use over SSH tunnels** (`tools/remote/serve.sh`).

### 7.2 Verdicts: still valid?
| Area | Verdict | Why |
|---|---|---|
| Python tooling (T0) | ✅ Valid, done | uv, ruff, Pyrefly, pytest and hypothesis are in place; the new code is checked by the ratchets |
| FastAPI + Pydantic (T1) | ✅ Valid, stronger | Remote use and background prefetch favour an async server with streaming responses. Pydantic is already in the reference's Loomy stack |
| numpy (T1) | ✅ Adopted | See above |
| **Parquet / Delta reading** | ⚠ **New gap: highest priority** | Loomy itself depends on **pyarrow, deltalake and DuckDB** (`loomy/requirements.txt`). The hand-written reader rejects ZSTD, LZ4, BROTLI and Delta deletion vectors, which are common in production lakes. Remote production data may therefore fail to load, so this is a correctness and coverage risk, not only style. Adopt **pyarrow 26 + deltalake 1.7** (Apache-2.0) behind the same `loomy_direct` functions, keep the stdlib reader as fallback, and prove equivalence on the test data |
| DuckDB (T2) | ✅ Valid, stronger | Loomy uses DuckDB with its `azure`, `delta` and `httpfs` extensions. That covers W24's remote ADLS + Delta source with the same tool the reference uses. Version: the team pins DuckDB 1.4.3 (extension alignment). Use 1.4.x wherever queries must also run in the team environment; 2.0.x LTS only for workspace-local caches |
| **Remote sources and caching (W24)** | ⚠ **New area, not in §3** | **Adopt:** **fsspec 2026.9 + adlfs** (or **obstore** 0.12, Rust object_store, Watch) for remote reads, and **psutil 7.2** for system memory instead of ctypes. **Keep hand-written:** the content-addressed store and RAM accountant. They are small and domain-specific (Loomy digests), and the mature alternative `diskcache` has had no release since 2023-08 |
| Compression codecs | ⚠ New | Covered by pyarrow. If any codec is still decoded outside Parquet: **cramjam 2.14** (MIT; snappy, lz4, zstd, brotli) instead of hand-written Snappy/LZF |
| Point clouds (PCD) | ✅ Hand-written is acceptable | The PCD format is small. **pypcd4 1.5** is the maintained reader if more variants appear |
| safetensors / Zarr bundle format (T2) | ✅ Valid, costlier | Producers grew (capture levels, recorder, patches, probe, Loomy export, schema 1.4). Do it as schema 2.0 with a 1.x reader, last |
| React/Vite/TS + three.js/deck.gl (T3) | ✅ Valid, stronger | `glPoints.js` and `OrbitView.js` re-implement what three.js `Points` / deck.gl `PointCloudLayer` provide. Acceptable as interim speed-ups |
| Rerun, FiftyOne, MLflow (T4) | ✅ Valid | W27 training probe: keep its own capture format, and keep the MLflow reader as the link to Azure ML run history |

### 7.3 Can we upgrade without affecting ongoing work? Yes, with these rules
1. **Never edit a file with another session's uncommitted changes.** Each step starts with `git status` on its
   files and waits for that work to be committed.
2. **Additive behind existing interfaces, with fallback** (the numpy pattern): the new library is a fast or
   complete path inside the same function. The stdlib path stays, and an equivalence test compares the two.
   Callers do not change.
3. **Parallel, not in place, for frameworks** (strangler):
   - FastAPI runs the same `App` on a second port, and the API contract tests run against both servers.
   - React lives in a new `web/` folder and calls the same API. The old `frontend/` stays the default until each
     tab reaches parity.
   - Once T3 starts, new tabs go to `web/` only, so the target stops moving.
4. **Gates unchanged:** the full `tools/dev/check.py` stays green, and the lint/type ratchets apply to new code.
5. **The bundle schema changes last**, in an agreed window, because every producer touches it.

### 7.4 Order (collision risk = overlap with work in flight today)
| Step | What | Packages | Collision risk |
|---|---|---|---|
| **U1** ✅ 2026-11-30 | pyarrow + deltalake path in `loomy_direct` (`parquet.py`, `delta.py`), stdlib fallback, equivalence test on the real test data | pyarrow 26.0.1, deltalake 1.7.0 | **None**: done without touching any file with pending work (see U1 result below) |
| U2 | psutil + fsspec/adlfs (or DuckDB azure/delta) inside W24 `resources/` | psutil, fsspec, adlfs | High now (W24 uncommitted). Hand to W24's owner, or start once it is committed |
| **U3** ✅ 2026-12-01 | DuckDB over Parquet for the evidence platform (W32 item 2), SQLite fallback, equivalence tests on both stores (see U3 result below) | duckdb 2.0.1 | Low: `stores.py` + new `parquet_store.py`, call sites only |
| U4 | FastAPI app in parallel with the stdlib server | fastapi, pydantic, uvicorn | Medium (`server.py` pending). Start after commit; it is additive (new module, second port) |
| U5 | `web/` React app, tab by tab | Node.js LTS + npm packages in §3 | Low for the new folder, but a freeze rule is needed (rule 3) |
| U6 | Bundle schema 2.0 (Parquet tables, safetensors tensors) | safetensors, zarr | High: every producer; agreed window |

**Recommendation:** start U1 now. It has the most value (production data coverage and correctness), no
collision, and the reference itself uses the same libraries.

### 7.5 U1 result (2026-11-30)
- **Engine:** `gtdebug_loomy_direct/arrow_engine.py`. `parquet.read_table` decodes through pyarrow the bytes it gets from
  `paths.read_bytes`, so the pluggable IO layer and the W24 disk cache still see every read.
  - **Values match the stdlib contract:** temporal values stay physical integers, INT96 is nanoseconds, MAP becomes a
    dict, and strings are separated from binary.
  - **Errors:** pyarrow failures are raised as `ParquetError`, as before.
- **Delta:** the stdlib log replay is kept (IO layer, `_file` per row). For deletion vectors, reader protocol > 1
  and checkpoint-only logs it now raises `DeltaUnsupported`, and `read_rows` reads the table with deltalake (DataFusion
  engine). That path logs a warning that it bypasses the IO layer, and gives `_file` = `None`.
- **Switch:** `$GTDEBUG_PARQUET_ENGINE` = `auto` (default) | `arrow` | `stdlib`. Without pyarrow, the stdlib reader is
  used automatically.
- **Evidence:** 9 new tests in `tests/loomy_direct/test_arrow_engine.py`:
  - every codec, both page versions, nested STRUCT/LIST/MAP, timestamps and INT96;
  - ZSTD/LZ4/BROTLI, which the stdlib reader rejects;
  - deltalake-written tables with partitions and overwrites;
  - a checkpoint-only log handed to deltalake;
  - **all 13 real Loomy Delta tables, the same rows with both engines**.
  - The suite also passes with `GTDEBUG_PARQUET_ENGINE=stdlib` and with the stdlib runner without pyarrow (module
    skipped). The reference integrity check is UNCHANGED after reading the real data with the new libraries.
- **Speed:** the same on today's 339-row metadata tables (about 0.2 s). The gain is coverage and correctness for
  production lakes.
- **Not touched:** `dataset.py`, `paths.py`, `export.py`, `cache_io.py` and `features/real_test_data.md` had another
  session's staged work. `features/real_test_data.md` still describes the stdlib reader only; update it when that work
  lands.

### 7.6 U3 result (2026-12-01): evidence store on DuckDB + Parquet
- **Adopted:** `duckdb==2.0.1` (the 2.0 LTS line; `uv add duckdb`, pinned in `pyproject.toml` + `uv.lock`). Only Parquet
  is persisted; DuckDB databases are in memory and rebuilt from `parquet/_catalog.json`, so the 2.0 storage-format
  break does not matter. The team's 1.4.x pin (§7.2) concerns queries that must also run in the team environment;
  the evidence platform is workspace-local.
- **Where:** `backend/gtdebug_backend/evidence/parquet_store.py` (writer + read-only query engine) behind the store
  interface in `stores.py`, which chooses the implementation: `$GTWB_EVIDENCE_STORE` = `auto` (default: DuckDB when
  importable) | `duckdb` | `sqlite`. SQLite stays as the fallback, and existing SQLite dataset versions stay
  queryable; materialising one with DuckDB selected copies it to Parquet with its stage caches.
- **Same results:** `tests/backend/test_evidence_stores.py` compares every table, every example query, cohort-eval
  (all fp modes), forensics, schema and validate between the two stores. The existing evidence tests
  (`test_evidence.py`, `test_evidence_crafted.py`) run against both. The examples were rewritten in the SQL subset both
  engines evaluate identically (`features/query_and_cohorts.md`, "Storage").
- **Measured:** query p95 at 10,240 frames 8.1 s (SQLite) vs 0.26 s (DuckDB), max 53.6 s vs 0.27 s, store 4.1 GB vs
  0.14 GB. Cohort-eval only ~20 % faster (Python-side analysis dominates; next step: push its aggregations into SQL).
- **Open:** `schemas/evidence_v1.md`, `docs/architecture/EVIDENCE_PLATFORM_DESIGN.md`, the Query tab help text and
  `tools/bench/bench.py` b3 still name `evidence.sqlite` (b3: run with `GTWB_EVIDENCE_STORE=sqlite`, or teach it the
  Parquet store). The DuckDB memory budget per dataset (`$GTWB_EVIDENCE_DUCKDB_MEMORY_MB`, default 25 % of RAM within
  0.5-8 GB) is not yet a registry setting.
