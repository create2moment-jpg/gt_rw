# Solution (configurator)

**Question it answers:** which product configuration am I looking at, what is wrong with it, and how do I fix it here?

A **solution** is one TOML file: the plugins a product needs and the values of their settings. The active one sits below
everything set on this machine, so it never overwrites your own settings:

`default < solution < hardware (auto) < config/*.toml < your settings < env GTWB_<KEY> < per-run`

Without an active solution (the default) nothing changes.

## The page (Workbench > Solution)
| Card | What you do there |
|---|---|
| Problems | Every problem has a button that fixes it: rename a mistyped key, remove a value that is not allowed, switch a needed plugin on, set a broken file aside |
| Solution | Choose one, or none. If your own settings hide values of it, *Use the solution's values* resets them |
| Save as my solution | Writes what is set now (without machine settings) to your own file |
| Plugins | Switch plugins on or off; state, version, origin, error. Tabs follow after *Reload page* |
| Configuration in effect | Every setting a solution can hold, by plugin, with the layer its value comes from. A key opens it in Settings |

Shipped solutions are never edited: a fix writes your own copy and makes it active. A fix rewrites your own file; if it had
comments, the original stays as `<id>.toml.bak` (then `.bak2`, ...). *Remove* renames your file to `<id>.toml.removed`. A broken plugin whose id belongs to a
working one, or a required one, only links to Diagnostics.

## The file
```toml
[solution]
id = "my_solution"            # equals the file name: my_solution.toml
title = "My solution"
description = "One line"      # optional
plugins = ["task.det3d"]      # optional: must be installed and switched on

[config]                      # setting keys, as shown in Settings
aeb.vehicle_classes = ["car", "truck"]
eval.score_thr = 0.4
plugins.disabled = ["integ.training"]
```

| Place | For |
|---|---|
| `solutions/*.toml` | shipped with this repository (examples: `sparse_detection.toml`; `player.toml`, the Sensor Player on its own: [sensor_state.md](sensor_state.md)) |
| `<plugin package>/solutions/*.toml` | shipped by an installed or local plugin, e.g. a private integration |
| `solutions/` next to your settings file | yours |

**Not allowed in a solution:** settings that belong to the machine, to you or to security: everything in the groups Resources,
GPU, Guard, Server, Compute and Local AI, the Model Forensic bridge, Storage, checkpoint folders and config paths, profiling, and
`solution.active` itself. They are declared `locked`; the page reports them as a problem and the value is ignored. So a solution
from somebody else can change thresholds, analysis options and plugins, but no folder, program or port, and no worker count or memory
and disk budget. How many samples an analysis keeps is an analysis option.

## In every run
Run Control writes the effective configuration to `<runs root>/_launcher/<job>.config.json` and names it in `GTDEBUG_CONFIG`. The
capture (also a sensor export) records it as `manifest.source.config`:
`{solution, plugins: {id: version}, values: {key: value}, hash}`. Locked and browser-only settings are not in it, so no local path
gets into a bundle. By hand: `run_capture --config-snapshot <file>`.

It is a record: capture applies nothing from it. **Compare** warns when two runs were started with different settings and names the
keys. Runs started in a terminal and older runs have no record; then there is no warning.

## Code
`backend/gtdebug_backend/solutions/` (file format, files, problems and fixes, snapshot), `settings/registry.py` (the layer,
`locked`), `ext/solution.py` (`/api/x/solution`), `adapters/capture/gtdebug_capture/config_snapshot.py`,
`frontend/js/tabs/ext/solution.js`. Tests: `test_solutions.py`, `test_config_snapshot.py`, `test_solution.js`.
