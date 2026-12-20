# Model Forensic bridge

**What it answers:** I want to recompute a model run on this machine: how do I get that run's checkpoint and composed config from Azure ML, and into Run Control, without a terminal?

**Status:** 🟡 built and tested against a fake `mf` program and in the browser (2026-12-20). A real Azure download has not been run from here: try one on the target (see "First run on the target"). Decision: `docs/decisions/0010-model-forensic-bridge.md`.

An optional add-on. The workbench uses your own Model Forensic (MF) tool as a separate process; it imports nothing from MF, never changes it and never sees your Azure credentials. Without MF the tab does not show and nothing else changes.

## Setup on the target
1. Put MF next to this workspace: `.../model_forensic_pipeline_v2` beside `.../gt_rw`. That is all: it is found automatically. Otherwise set the environment variable `GTDEBUG_MF_PATH` (or `GTWB_MF_PATH`) where the backend runs, or `path` in `config/mf.local.toml`. Precedence: setting, then environment, then the sibling folder, then off. A value that is set but is not an MF folder is reported in the tab, not skipped. These settings are read-only in the Settings tab (see below).
2. MF needs its own environment (its README says how; the bridge looks for `<MF folder>/.venv`). The bridge starts the `mf` program of `<MF folder>/.venv/bin/mf`, else `mf` on the PATH. To use something else set `GTWB_MF_COMMAND` (or `command` in `config/mf.local.toml`): a command line such as `/opt/mf/bin/mf`, or a JSON list `["/usr/bin/python3", "-m", "model_forensic.cli.main"]`. It is split at spaces and never goes through a shell.
3. Do the Azure sign-in in MF itself (`az login`, and MF's `config/azure.local.yaml` / `mf init`; `mf doctor --live` checks it). The bridge passes the workbench's environment through so the same login works; it stores and shows no credentials.
4. Open the **Model Forensic** tab (Training section). The first card says "Model Forensic <version> found" with the folder, the download folder and the command, or why not.

Settings (group Advanced): `mf.enabled` (default on; off = routes answer 404, tab hidden, nothing is ever started; the page must be reloaded to see the tab appear or disappear, the probe runs once at start), `mf.timeout_s` (default 7200 s), and three **read-only** ones, because they decide which program the backend starts and which folder it reads: `mf.path`, `mf.command`, `mf.cache_dir`. The Settings tab shows them but cannot change them; set them where the backend runs: environment `GTWB_MF_PATH` (or `GTDEBUG_MF_PATH`), `GTWB_MF_COMMAND`, `GTWB_MF_CACHE_DIR`, or `config/mf.local.toml` (git-ignored; `path = "..."`, `command = "..."`, `cache_dir = "..."`). `mf.cache_dir` empty means what MF itself uses (it follows MF's `Settings.load`): `storage.artifacts_dir` of `config/storage.local.yaml`, else of MF's config file (`MF_CONFIG`, default `model-forensic.yaml`), else `<MF_DATA_DIR or the file's top-level data_dir, default .mf>/artifacts`; relative paths resolve under `MF_HOME` (default the MF folder). Not covered, set `GTWB_MF_CACHE_DIR` then: YAML flow style or anchors, a `--config` given only on MF's own command line, a storage change made in a running MF server.

## The flow
1. Enter the **run id** (the Azure ML job name; `<workspace>:<run id>` if you use several MF workspaces), choose what to download, press **Download**:
   - *Checkpoint and composed configs* (default): two downloads one after the other, `--profile checkpoint_only` then `--profile configs`;
   - *Checkpoint only* (`stage_output/checkpoints/last.ckpt`, several GB) or *Composed configs only* (`summaries/train/composed_config.yaml`, `summaries/evaluate_torch_offline/composed_config.yaml`).
   The button runs `mf download <run> --profile <p> --yes` (`--yes` skips MF's confirmation for downloads above 5 GB; pressing Download is that confirmation).
2. MF prints no progress while it downloads. The tab shows the step, the elapsed time, the log tail and a **Cancel** button. A download is resumable: run it again after a cancel or timeout and MF continues. One download runs at a time; a reload of the tab follows a download that is still running.
3. When it ends the tab checks the files in MF's cache: a checkpoint and the composed configs must exist. Exit 0 with nothing usable, a failed file (MF exits 0 but prints "k failed"), or a cache folder that differs from what the bridge assumed (set `mf.cache_dir`) are failures with a message.
4. **Downloaded runs** lists every run that has a `download_manifest.json` in MF's folder, with checkpoint, composed configs and their paths (also runs you downloaded with `mf` on the command line).
5. **Use for recompute** puts the checkpoint path into Run Control -> *Evaluate a checkpoint* (field "Checkpoint", other values you typed are kept) and opens Run Control. Pick the config name there. **Copy path** copies a path.

## Limits
- **The composed config cannot be loaded into Run Control.** Its Config field is a name from the reference's `config_collection.py`, not a file. The composed config's path is shown so you can compare it with the config you pick; letting a recompute run from a composed YAML would be a change to Run Control and the reference's config loading, not part of this add-on.
- Run Control's file browser only shows folders from `model.checkpoint_roots` and a few defaults. The path from MF is filled into the field and checked when you press Start; to browse to it, add MF's download folder to **Checkpoint folders** (`model.checkpoint_roots`).
- A LAN-bound backend (not `127.0.0.1`) refuses to start a download (403) unless `GTWB_ALLOW_LAUNCH=1` is set where it runs; use an SSH tunnel to a loopback-bound backend. This applies to every POST of the tab (download, cancel, kill). POST bodies must be JSON.
- No download outlives the backend. A normal stop or SIGTERM kills the download; if the backend was killed hard (SIGKILL, crash) while a download ran, the tab shows that process (only when its recorded start time still matches; if that cannot be verified it says to check it yourself and does not block or kill); a new download waits until it ends or you press **Kill it**. A second download while one runs is refused (409).
- Only `download` is run. No listing of Azure runs, no `mf sync`, no `mf serve` (its default port 8765 is the workbench's).
- MF's cache is MF's: its retention and `mf cache-clear` apply; a checkpoint removed there disappears from the list (the list reads the disk each time).
- POST routes use the same guard as the other extensions: another origin (or a non-loopback Host on a loopback-bound server) is refused with 403.
- Output kept per job: the last 400 lines, 1 MB at most. Secrets are masked (bearer tokens, JWTs, `key=value` of secret-like names, values of secret-named environment variables).

## First run on the target (not verified from here)
1. `mf doctor --live` in the MF folder works (this is MF's own check).
2. In the tab: status ready; download *Composed configs only* of a small run first; then *Checkpoint only* of the run you recompute; check the paths shown exist.
3. *Use for recompute*; in Run Control the Checkpoint field holds the path; start a short evaluation.
If the status says the command cannot be started, set `mf.command`. If a download finishes but "its files cannot be found" or "bridge looks in", set `mf.cache_dir` to the folder named in the message.

## Backend
`GET /api/x/mf_bridge/status` (always 200), `POST downloads` `{run_id, profile}`, `GET downloads`, `GET downloads/{id}?tail=N`, `POST downloads/{id}/cancel`, `GET runs`, `GET resolve?run=<ws:run id>` (every path verified to exist inside MF's download folder). Run ids: letters, digits, `_ . -`, optionally `<workspace>:` first, at most 128 characters, never starting with `-` (so they cannot be options). Package `backend/gtdebug_backend/mf_bridge/`, extension `backend/gtdebug_backend/ext/mf_bridge.py`, tab `frontend/js/tabs/ext/mf_bridge*.js`. The tab's nav entry is hidden until `status` says `available` (the registry's `probe`).

Why not the workbench's job framework (`gtdebug_backend/jobs`)? It models deterministic, content-keyed, chunked computations over a run with persisted results; a download is a side-effecting process with no chunks and nothing to cache, so the bridge has its own small runner (one thread per job, cancel, time limit).
