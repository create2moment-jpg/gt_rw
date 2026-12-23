# Paths & variables, user mode and developer mode

Settings > Paths & variables fixes a wrong folder without a terminal.

## Paths
Model project, model Python, Model Forensic, dataset folder, results store. Each has a check (found / missing / wrong, from files only),
Browse, and "Use suggested" when a candidate is found (model project: the nearest folder above the workspace that holds `evaluate.py`).

| Row | Stored in |
|---|---|
| Model project | `config/reference_project.local.toml`, `[reference] path` (read by `reference_path()` and `reference_root()`) |
| Model Python | user settings file, `paths.var.GTVAL_PYTHON` |
| Dataset folder, results store | the settings `sensor_state.dataset_folder`, `sensor_state.store_folder` |

Saving another results store closes the results folder of one model that is open (`sensor_state.results_folder`) when its scene facts are not in the new store,
and says so. A folder that does not exist changes nothing else.

Saving the model project also stores it as `paths.var.GTDEBUG_REFERENCE_PATH`, so commands started here use it even when the shell or
`env.local.sh` sets `GTDEBUG_REFERENCE_PATH`; in a terminal the variable still wins. The stored folder counts only while it equals the
config file and `evaluate.py` is still there. Model Python is given only to commands that need the model environment (the overnight run
included). Folder checks have a time limit, so a hung network drive is reported instead of blocking the page.

## Variables (developer mode)
The list holds the declared variables (`paths_page/variables.py` KNOWN, the integration's `paths_info.KNOWN`, the fields of the command
table) and your own.

Precedence for a started command: the value sent by the form > Settings > `env.local.sh` > shell > default. An emptied field or an
unticked box is a value: Settings does not replace it (only Model Python, where empty means "as in Settings"). Variables that are no
field of the form are shown above Start ("Also given from Settings") and their names are kept in the job record (`extra`).

Own variables reach commands started from Run Control, not the terminal. A name is allowed only if the tool declares it, it starts like
one of the tool's own variables (`NIGHT_`, `EVAL_`, `SENSOR_`, ...) or it is on the short list of proxy, thread and GPU settings. On
top of that refused: names that change what programs load or run, the workbench's guards, `STOP_GRACE_S` and `WORKBENCH_PORT` (read when
the workbench starts), secret-like names and values with a login or access key. Nobody can declare a `paths.var.*` setting, so
`PUT /api/settings` and import cannot write them. They are not exported with settings and not part of solutions.

Every change needs a loopback-bound workbench (or `GTWB_ALLOW_LAUNCH=1`), the same origin and JSON.

## User mode and developer mode
Settings > Appearance > Developer mode (default off). User mode lists the daily commands (`daily` in the command table) and every command
used before; a search by name finds the others, marked "developer command". The mode only decides what is shown: it is no protection.
