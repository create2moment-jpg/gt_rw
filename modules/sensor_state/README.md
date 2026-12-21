# sensor_state

Computes, once per dataset, **facts about every labelled object**: what was there and what each sensor could see
(radar points, lidar points, speed from the track, ...). The result is a folder of Parquet tables with a manifest.
Unknown values stay empty; they are never written as 0 or "no".

Part 1 of the module: the fact groups `recording`, `frame`, `object`, `track` (the spine, made by the core),
`object_motion`, `object_radar`, `object_lidar` (`object_camera` and `object_history` write empty rows marked
`not_computed`), the object store, and the commands below. The core knows no dataset format: a dataset reader comes
from a plug-in package (see "Plug-ins"); the reader `synthetic` (small scenes made in code) is built in.
Matching, questions and answers are not part of this step; the layout has places for them (`runs/`, `matches/`,
`answers/`).

Needs Python 3.12 or newer, `numpy`, `pyarrow`, `duckdb`. Nothing else, no network.

## Use

```
python -m sensor_state capabilities --json
python -m sensor_state doctor   --json [--plugin NAME] [--reader NAME --data <folder>]
python -m sensor_state build    --reader NAME --data <folder> --out <store> [--plugin NAME] [--profile P] [--workers 4] [--set facts.object_radar.margin_m=0.3] [--dry-run]
python -m sensor_state list     --store <store> [--version ID] --json
python -m sensor_state schema   --json
python -m sensor_state validate --store <store> [--version ID] --json
python -m sensor_state views    --store <store> --dialect duckdb|spark
python -m sensor_state gc       --store <store> [--dry-run]
python -m sensor_state config   --profile 1v5r --json
```

Every command prints exactly one JSON object with `--json` (also to a file with `--result-file PATH`). Exit codes: 0
done, 1 done with problems, 2 wrong use or input, 3 versions do not fit (e.g. a store of an older layout: build it
again), 4 stopped or failed (run again). `--plugin NAME` works on every command.

The same commands exist as Python functions (`sensor_state.build(...)`, ...) and return a `Result`;
`sensor_state.read_table(store, "object")` reads one table of the newest dataset version.

## What a build does

* The unit of work is one fact group of one recording. Each result is an object file `objects/<fingerprint>.parquet`
  with a small file `objects/<fingerprint>.json` that is written last; the name is a hash of the group, its version and
  settings, the objects it needs, the reader and its settings, and the content of the recording. An object is never
  rewritten.
* A build writes a dataset version `datasets/<id>/manifest.json` (the list of objects per group and recording) last,
  then one entry in `catalog/`. Without that entry the build is not visible. A stopped build continues where it
  stopped (finished objects are reused); a second identical build does nothing; one added recording computes only that
  recording; changing one group computes that group and the groups that need it.
* `build.workers = N` computes recordings in N processes. Only the coordinator writes the manifest and the catalog;
  the result is the same with 1 and with 4 workers. A sensor sample is decoded once per frame and only for groups that
  declare the sensor.
* Nothing is deleted by a build. `gc` deletes the objects that no dataset version lists (`--dry-run` shows them).
* Readers of the data use the manifest or the generated views (`views`), never a path pattern.

## Where the store is

`--out` (or `store.location` in a config file) is a folder or a URI such as `file:///data/ss/v1`,
`abfs://container@account.dfs.core.windows.net/ss/v1` or `s3://bucket/ss/v1`, opened with `pyarrow.fs`. One commit
approach everywhere: objects are written once; the small files (manifest, catalog entry, `store.json`) are written to a
temporary name and renamed on a local folder, with a plain put on object storage. Choose with `[store]`:

* `format = "parquet"`, options in `[store.parquet]` (`compression`, `compression_level`, `row_group_rows`).
* No credentials in config files (such a key is refused). Log in through the environment or the machine identity, as
  pyarrow does; the user info and query string of a URI are never printed or stored.
* A store of the earlier layout is refused with exit code 3 and the text "build it again".

## Plug-ins

A plug-in is a package that adds dataset readers, fact groups and profiles through the public API (`ReaderSpec`,
`FactSpec`, `DatasetReader`). Nothing is switched on because it is installed: name it in `[plugins] enabled = [...]` or
with `--plugin NAME` (an entry-point name of the groups `sensor_state.readers` / `sensor_state.facts`, or a module). A
plug-in declares the plug-in API range it supports (`PLUGIN_API = (low, high)`); one that fails to load or does not fit is
left out and shown by `doctor`; the others still work. `build.facts` lists the fact groups to build (the spine is always
built); fact groups of a plug-in must be listed there or in a profile of the plug-in.

## Versions

Six numbers (see `sensor_state.core.versions`, `capabilities`): store layout, core tables, each fact group, CLI
contract, plug-in API and the package version. `tests/fact_sources.json` holds a hash of the source of every fact group;
a change of the code fails `test_a_changed_fact_source_must_be_acknowledged` until the version is bumped (when results
change) and `python tests/fact_sources.py` is run on purpose.

## CLI contract

Result files: `src/sensor_state/contract/schemas/<command>.schema.json` (JSON Schema, one per command and one for the
envelope). `sensor_state.contract.check(value, schema)` is a small validator for the subset they use.

## Privacy

No position on earth, street, city, vehicle number or recording name is read or stored. Metadata comes from an
allow-list; the country code may stay. Car position is relative to the first frame.

## More

* Design and diagrams: [docs/DESIGN.md](docs/DESIGN.md)
* Requirements and interface: `feature_development/sensor_state_evaluation_platform/` in the gt_rw repository
  (`MODULE_REQUIREMENTS.md`, `MODULE_INTERFACE.md`).

## Tests

```
python -m pytest -p no:cacheprovider tests
```

Real-data tests live in the plug-in packages. `tests/test_independence.py` runs a copy of this folder alone and a scan for
supplier names (skipped when `tools/dev/supplier_scan.py` is not found above the module).
