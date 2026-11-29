# 0001: Use Loomy for all real-data loading

- **Status:** accepted (owner, 2026-11-29: "we use loomy to do the dataloading … we can use loomy if there are no disadvantages")
- **Scope:** how the workbench obtains real data (images, GT boxes, calibration, odometry, point clouds) for bundles.
- **Changes to the reference:** none.

## Context
- **Test data:** a real Loomy dataset ships in the reference at `xtorch_usecases/tests/xtorch_usecases_tests/test_data/multimodal/dyo_ground_truth_loomy`. It has 2 recordings in Delta Lake format, 534 Parquet rows (Snappy), 20 labelled frames (JSON), 260 JPEG images and 60 PCD clouds. All splits link to `train`.
- **Option A:** read this data with our own stdlib reader (Parquet/Delta/PCD).
- **Option B:** use Loomy and the model's own data module, exactly as training and evaluation do.

## Decision
Option B. Real data enters the workbench **only through Loomy and the GT config's data module**, inside the model environment.

In practice:
- the capture adapter (`adapters/capture`) already loads data this way for model runs;
- add a **GT-only capture mode** (`run_capture --no-model`): the same loader and conversion, no checkpoint and no GPU. It produces bundles with real images, GT boxes, calibration and ego poses, with empty detections.

We do **not** write our own Parquet/Delta reader.

## Why (advantages of Loomy)
- **No drift:** the same sample association, calibration conventions, coordinate frames, label filtering (BEV range, `MAX_BOX_COUNT`, ghost filter) and label mapping as training/eval (`AllianceBevBox3dLoaderConfig`, `SD/data_converter.py`).
- **Format variety:** the two recordings already use different label JSON variants (with and without `format_version`), and Loomy handles both.
- **Scales:** it works for full datasets and blob storage, not only the 228 MB test copy.
- **Less code:** no second implementation to maintain.

## Disadvantages checked
| Concern | Finding | Mitigation |
|---|---|---|
| Heavy environment | `loomy/requirements.txt`: pyarrow, deltalake, duckdb (+ extensions), ray, opencv, image-rs, pydantic, azure SDKs, a custom `pillow-heif` build, the internal `xflow-azure-tools`; Python `==3.12.*` (`loomy/pyproject.toml`) | Run only where the model environment exists (GPU/AML or a CPU box with that env). Not installed on this PC: it needs downloads, internal packages and owner approval (roadmap B3) |
| Torch | `loomy/src` imports no torch; the GT data module (xtorch) does | GT-only mode runs on CPU in the model env |
| Writes into the dataset | On-disk DuckDB stores are created only in dataset-creation pipelines (`loomy/src/loomy/orchestration/pipeline.py:206,265`, `ray/ray_pipeline.py:361`); reading defaults to in-memory stores (`core/catalogs/deltalake_table_local_stores.py:144`, `warehouses/duckdb.py:77`) (inference) | Copy the test dataset into the workspace (`artifacts/data/`) before reading, as the capture README recommends, and run `integrity.py verify` after the first run |
| Bytecode/cache writes when importing reference code | Possible `__pycache__` | Already handled by the capture adapter's isolation (`-B`, `PYTHONPYCACHEPREFIX`, cache env vars redirected) |
| This PC cannot load real data | True | Bundles are produced in the model env and copied here; the workbench needs no Loomy |

## Consequences
- **Backlog:** add "GT-only capture mode", which also unblocks V4 (overlay alignment with real calibration) and the camera-index/label-field questions without a checkpoint.
- **Dropped:** the stdlib Parquet reader idea. A throwaway footer probe was used only to confirm the format; it is not part of the workspace.
