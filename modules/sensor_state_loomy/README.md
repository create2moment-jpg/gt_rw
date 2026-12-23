# sensor_state_loomy

Plug-in of the `sensor_state` module: the dataset reader `loomy` for a local Loomy folder (Delta tables, JSON labels, PCD
point clouds, read-only, no personal data). Supplier names live only here, not in `sensor_state`.

```
python -m sensor_state build --plugin sensor_state_loomy --reader loomy --data <folder> --out <store>
python -m sensor_state build --plugin sensor_state_loomy --profile loomy --data <folder> --out <store>
```

Installing the package switches nothing on: name it with `--plugin sensor_state_loomy` (or the entry-point name
`--plugin loomy`) on any command, or in your config file:

```
[plugins]
enabled = ["sensor_state_loomy"]
```

The reader settings are `[reader.loomy]` `split`, `label_stream`, `task` and `dataset_name` (see `config`); the reader
reports its `label_set` (label stream and processor version), `frame_clock` (the label stream: frames are the label times)
and a content `fingerprint` per recording, so a corrected label table recomputes only the recordings it changed. `content_fingerprint` is the same without the
bookkeeping of the catalogue, so another `catalog_version`, `split`, name or folder recomputes only what differs. The
package declares `PLUGIN_API = (1, 1)`.

The package exposes `READER` (a `ReaderSpec`) and `PROFILES` (profile name -> TOML text). It imports only
`sensor_state.core.model`, `sensor_state.core.spec` and `sensor_state.core.errors`.

## Tests

```
python -m pytest -p no:cacheprovider tests
```

Needs `sensor_state` importable (installed, on `PYTHONPATH`, or the folder next to this one). The real-data tests need
`SENSOR_STATE_LOOMY_SAMPLE` (a Loomy data folder) and are skipped without it. `tests/test_independence.py` runs a copy of
both folders alone.

## Facts per second

If a recording lists the stream `scene_metadata` in `streams_info`, the reader's `scene_seconds(recording)` returns one `SceneSecond` per sample with the flags (highway, ramp, tunnel, intersection, roundabout), the road type and the ego speed (only used for the clock check); position, street and city of the sample are never read. The stream's times are Unix, the frames' are TAI, so the fact `frame_scene` finds the shift itself. A dataset without the stream (the real sample has none) builds as before; `doctor` says in words that facts per second are not available.
