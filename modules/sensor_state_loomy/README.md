# sensor_state_loomy

Plug-in of the `sensor_state` module: the dataset reader `loomy` for a local Loomy folder (Delta tables, JSON labels, PCD
point clouds, read-only, no personal data). Supplier names live only here, not in `sensor_state`.

```
python -m sensor_state build --plugin sensor_state_loomy --reader loomy --data <folder> --out <store>
python -m sensor_state build --plugin sensor_state_loomy --profile loomy --data <folder> --out <store>
```

`--plugin` can be left out when the plug-in is installed (entry point group `sensor_state.readers`), or when
`[plugins] modules = ["sensor_state_loomy"]` is in your config file.

The package exposes `READER` (a `ReaderSpec`) and `PROFILES` (profile name -> TOML text). It imports only
`sensor_state.core.model`, `sensor_state.core.spec` and `sensor_state.core.errors`.

## Tests

```
python -m pytest -p no:cacheprovider tests
```

Needs `sensor_state` importable (installed, on `PYTHONPATH`, or the folder next to this one). The real-data tests need
`SENSOR_STATE_LOOMY_SAMPLE` (a Loomy data folder) and are skipped without it.
