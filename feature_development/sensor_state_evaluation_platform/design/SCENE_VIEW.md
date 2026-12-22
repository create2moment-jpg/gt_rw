# Sensor state in the workbench: table, click, see the object (card S4.1, first part)

Owner request (2026-12-22): load the sensor state in the tool, click an object of a sequence, see its box in the image and
in the 3D point cloud to verify the claim. Sensor data is not saved again; it is read from the existing data.

## No data twice: each fact has one home

| Data | Home | Everyone else |
|---|---|---|
| images, point clouds, calibration, labels | the original dataset (read-only) | reads on demand |
| facts per object | sensor state store | reads the files the manifest lists |
| predictions, matches | their own units in the store (S2) | join by key |
| workbench | nothing | keeps only a bounded cache in memory; it can always be dropped |

A row carries keys, never sensor data: `recording_key` + `frame_time_ns` + `object_key`. That is enough to find the scene.

## Parts (ports and adapters)

```
sensor state store --manifest, Parquet--> StateStore (read-only, DuckDB) --> table, filters  --click--+
                                                                                                      v
original dataset --> adapter --> SceneSource (port): scene(recording_key, frame_time_ns) --> image, 3D, BEV + box
                    (integration)
```

- **SceneSource** (defined by the workbench core): `cameras`, `image`, `points`, `calibration` of one frame. Lazy: nothing is
  read before it is drawn. The integration provides the adapter for its dataset; another dataset = another adapter.
- **StateStore reader**: reads manifests and files; it does not import the sensor_state module (`modules/README.md`).
- **View**: the existing camera, BEV and 3D components, fed with the same data shapes as a run.
- Facts are shown as stored. The viewer computes nothing, so that what you see is what the table claims.

## Safety and size
Only the folders named in the settings are read (dataset and store), read-only, paths never come from the browser: the
browser sends keys. Points are decoded once per frame and kept in a cache with a size limit. Tables are paged on the
server; 1000 recordings (2 M rows) never go to the browser at once. The plug-in is off by default.

## As built (2026-12-22)
- No page of its own: the facts are a layer of the Sensor Player, which can also run alone (`features/sensor_state.md`).
- The scene of one frame became a **run**: `RecordingSource` extends `SceneSource` with recordings, labels and ego motion, and
  `store_virtual.VirtualRun` gives it the shape of a bundle. The routes `scene`, `image` and `points` of the first draft are gone:
  the routes of a run serve the same data once.
- "The viewer computes nothing" holds for facts. The player counts the points in the drawn box itself, next to the stored count, as a check.
