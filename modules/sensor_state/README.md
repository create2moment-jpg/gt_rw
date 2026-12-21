# sensor_state

Computes, once per dataset, **facts about every labelled object**: what was there and what each sensor could see
(radar points, lidar points, speed from the track, ...). The result is a folder of Parquet tables with a manifest.
Unknown values stay empty; they are never written as 0 or "no".

Part 1 of the module: dataset readers `loomy` (a local Loomy folder) and `synthetic` (small scenes made in code),
the fact groups `recording`, `frame`, `object`, `track`, `object_motion`, `object_radar`, `object_lidar`
(`object_camera` and `object_history` write empty rows marked `not_computed`), the store, and the commands below.
Matching, questions and answers are not part of this step.

Needs Python 3.12 or newer, `numpy`, `pyarrow`, `duckdb`. Nothing else, no network.

## Use

```
python -m sensor_state doctor   --json
python -m sensor_state build    --reader loomy --data <loomy folder> --out <store> [--profile gt] [--set facts.object_radar.margin_m=0.3]
python -m sensor_state list     --store <store> --json
python -m sensor_state schema   --json
python -m sensor_state validate --store <store> --json
python -m sensor_state config   --profile 1v5r --json
```

Every command prints exactly one JSON object with `--json`. Exit codes: 0 done, 1 done with problems, 2 wrong use or
input, 3 versions do not fit, 4 stopped or failed (run again). A second identical `build` does nothing; changing a
parameter or the version of one fact group computes only that group and the groups that need it.

The same commands exist as Python functions (`sensor_state.build(...)`, ...) and return a `Result`.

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

The real-data test needs `SENSOR_STATE_LOOMY_SAMPLE` (a Loomy data folder) and is skipped without it.
