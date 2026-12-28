"""The six version numbers (DR-14). A minor step adds something; a major step renames, removes or changes a meaning."""

LAYOUT_VERSION = "2.0"  # folders, store marker, manifests, catalog
CORE_TABLE_VERSION = "1.0"  # columns of the spine (recording, frame, object, track)
CONTRACT_VERSION = "1.10"  # envelope, commands, result schemas of the command line (1.1: `combine`, `build --append`; 1.2: `add-run`, `match`, `ask`, `compact`, `build --shard`, `--workers auto`, `gc --drop-compact`, `views --per-recording`; 1.3: `sets`, the tables per sensor, `estimated_rows` null where not known; 1.4: `--sensor-set`, result field `sensor_set`, `views --recording`, `why` without `model_cameras`; 1.5: `report`; 1.6: `versions`, `build` tells `recordings_computed` and `taken_over`; 1.7: `link`, `take-run`, `--base`, results folders; 1.8: `label`, `training_run`, `checkpoint_name`, `tags` and `remark` in `list` and `report`; 1.9: `--evaluation-range` and `--evaluation-grid` of `add-run` and `match`, the result `outside_range`, `evaluation_range` in the answers, `export --any-class`; 1.10: `budget`)
PLUGIN_API = 1  # what plug-ins see: ports, specs, the fact context; a plug-in declares the range it supports
# the version of each fact group is `FactSpec.version`; the package version is `sensor_state.__version__`
