# History rewrite (2026-11-29)

On the owner's request every commit was rewritten to author/committer `Jarvic <jarvic@localhost>` and co-author trailers were removed. Trees are byte-identical; only hashes changed. Old short hashes cited in documents resolve through this table (old → new).

| Old | New | Subject |
|---|---|---|
| `f6f1b9f` | `ccb77bc` | Set up isolated GT research workspace |
| `25625ed` | `6bf0b3f` | Add complete baseline manifest of the reference project |
| `bbaa4ce` | `e1beddf` | Add Phase 1 discovery notes and documentation plan |
| `0168acf` | `668f3b5` | Add Phase 1 discovery report |
| `ff14f7f` | `a090b08` | Add findings register and architecture overview |
| `6fc60e9` | `d245692` | Add research roadmap (P0-P4) and workbench design |
| `cfa5213` | `7330074` | Add gtdebug artifact schema v1 and workbench API contract |
| `d2eb14c` | `e7e9dc0` | Add GT model documentation: config, modules, queries, sampling, training, inference, tensors |
| `7620c49` | `280725d` | Complete Phase 2 docs: eval/viz infrastructure, code navigation, prior work survey |
| `86bc646` | `8cf489f` | Add capture adapter for the GT model (forward hooks, schema-v1 writer) |
| `4f7303a` | `c5ce576` | Add workbench analysis backend and synthetic artifact generator |
| `903e557` | `56ed257` | Add roadmap folder tracking implemented and planned work |
| `8e0fcdf` | `2f06e8e` | Integrity guard: owner-approved non-blocking ignore globs |
| `856cc42` | `ebc0195` | Add workbench frontend, verified in the browser |
| `66ff06a` | `40d2ec2` | Independent-vendor philosophy and patch-based integration package |
| `58d5742` | `df39243` | Decision 0001: load real data only through Loomy |
| `c67dbfc` | `f33fb0f` | Decision 0002 and schema 1.1: config-agnostic workbench |
| `9639dc6` | `37b3f40` | Capture adapter change set for gt_workbench/, with integrated mode |
| `e251978` | `d16a70f` | Add workstreams W1-W6, design-study template, sensor explorer design |
| `de2ac27` | `3748218` | Roadmap: encoder study (W7), data clean-up backlog (W8), GT north star |
| `d4971ca` | `0e97156` | Add assistant guide (AGENTS.md) and Copilot instructions |
| `84db80b` | `a3a81f8` | Add features/ catalogue: what the tool does and how to use it |
| `e00d93b` | `e40c9dd` | Design study: queries, temporal memory and tracking (DC-Q-01..13) |
| `23260d8` | `b9f1c01` | Design study: fusion, sampling, decoder (DC-F-01..17); findings F-56, F-57 |
| `34e4327` | `9702659` | Sensor and classical-methods study; findings F-58..F-60 |
| `bfb6fdd` | `77f5d20` | Design study: 1v5r camera-radar online model (DC-R records) |
| `14c336f` | `e169e9f` | Design study: targets, matching, losses, denoising, weighting (DC-T-01..18) |
| `41b4f90` | `278c21d` | F-58: record owner context and voxelizer config evidence |
| `1dd7b53` | `450977e` | Add runtime check for F-58 (lidar delta_t NaN) |
| `cfafc5e` | `3bd9c57` | Design study: camera, lidar and radar encoders (DC-E-01..16) |
| `9ef529b` | `a96e4ef` | Config-agnostic backend, capture adapter and synthetic runs (schema 1.1) |
| `18e0647` | `24ba8b2` | Config-agnostic frontend, verified against the real backend |
| `ec10059` | `5fb2152` | Plans: GT deep dives (DD-01..08) and online 1v5r documentation set |
| `de06364` | `a20e2d6` | Add scenario_study: levels, scenarios, GT vs 1v5r (README and template) |
| `70cbda0` | `2b494a2` | Findings register: merge 49 study candidates (F-61..F-97), add triage |
| `28869ea` | `81f0425` | Scenario study: SAE levels and capability catalogue (CAP-01..39) |
| `fb40236` | `a0227c5` | GT deep dives: one frame worked end to end (DD-02), compute and memory budget (DD-05) |
| `f8516c4` | `9a3f63e` | Online 1v5r docs: module reference, feature extraction and sampling, tensor reference |
| `237da3e` | `c0dd644` | Scenario study: motion scenarios SC-01 fast ego rotation, SC-02 cross traffic, SC-03 turning targets |
| `e82441e` | `5ae68af` | GT deep dives: temporal dynamics (DD-06) and failure-mode catalogue (DD-08) |
| `ff4769a` | `1693fdb` | GT deep dives: code walkthrough of all 28 SD files (DD-03) and math appendix (DD-04) |
| `f746142` | `134647d` | Online 1v5r docs 01,02,04,06,07,09-12 and false-positive scenarios SC-04..SC-07 |
| `59737df` | `ae0efc8` | GT deep dive DD-01 data pipeline; scenario study 02 operating conditions (2 Hz training vs 15 Hz inference) |
| `a35a7b3` | `788e4eb` | DD-07 evaluation pipeline; scenarios SC-08, SC-09, SC-14; design-study SUMMARY; F-58 re-assessed |
| `2828b07` | `a32590e` | Scenario study synthesis: expectation matrix (03) and improvement plan (04) |
| `2cde33b` | `d669b59` | Roadmap, feature catalogue, README and AGENTS: link deep dives, 1v5r docs, scenario study, SUMMARY |
| `9a8c713` | `2c8e278` | Findings register: merge 164 candidates (F-98..F-176), new triage; knowledge index |
| `151164e` | `13f7432` | Design and backlog for sensor player, evidence platform, studies + AI assistant, loss study, eval study; extension hooks |
| `eac6712` | `7cd9f33` | Evaluation and metrics study with GT evaluation protocol v1 |
| `949cffa` | `2d81f34` | Loss-balancing study and Training & Loss tool |
| `bb4c73f` | `4e48af3` | Sensor player: schema 1.2 sensor data, point/box inspection with interpretation hints |
| `50d15ba` | `d6232f7` | Evidence platform: query-first evaluation over versioned state (owner brief) |
| `bc74c33` | `a913427` | CORS allows POST; catalogue and roadmap updated for W12-W17 |
| `f993c5c` | `092819b` | Findings: merge evaluation-study candidates EV-C1..C8 as F-177..F-184 |
| `8a68b6e` | `52995d1` | Insights: 670 deterministic studies and localhost-only AI assistant with 371 prompts |
| `890cfc7` | `4fee8e3` | Design: explainable sparse detection (schema 1.3) and FP backtrace; W18 top priority |
| `b62602c` | `fc08cd2` | Capture: schema 1.3 explain level (scoring/top-k/memory, Hungarian cost terms, exact per-map contributions, DN replay, ablations + attribution) |
| `b0eb587` | `50e8189` | FP Backtrace and Sparse Internals tabs; synthetic explain run with planted FP causes |
| `c7226d9` | `75e3974` | Roadmap: W18 done on synthetic |
| `118330f` | `1ca1bf3` | Backlog: real-time debugging gaps W19-W23 |
| `985c83c` | `eb3a94a` | Real-time debugging: what-if replay, FP population search, trace diff (W19-W21) |
| `5a3a9c9` | `f57d5fa` | Design: flight recorder and feature patches contract (schema 1.4) |
| `1b928fc` | `91fbeb6` | Decision 0003: best-in-class technology stack and tool-selection policy |
| `f035ebf` | `ac1376d` | Capture: flight recorder, feature patches, automatic ego motion (schema 1.4) |
| `9967fed` | `ac1376d` | (pre-amend copy of the last capture commit, briefly on GitHub) |
