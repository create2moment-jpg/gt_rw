# Write a plugin

A plugin adds routes, settings, job kinds and tabs to the workbench without changing it. Design:
[PRODUCT_ARCHITECTURE §4](../architecture/PRODUCT_ARCHITECTURE.md). Rules of the manifest: the docstring of
`backend/gtdebug_backend/plugins/manifest.py`.

**A plugin is trusted code.** It runs with the rights of the workbench. Install only code you trust.

## Smallest example
```
plugins/                    <- in the workspace root, git-ignored
  my_plugin/
    __init__.py             <- may be empty
    plugin.toml
    http.py
    static/tab.js
```

`plugin.toml`
```toml
[plugin]
id = "app.my_plugin"
kind = "application"
version = "1.0.0"
api = ">=1,<2"
description = "Counts the runs"

[provides.routes]
my_plugin = "my_plugin.http"

[[provides.tabs]]
id = "my-plugin"
label = "My plugin"
section = "debug"
module = "tab.js"
```

`http.py` (served at `/api/x/my_plugin/...`)
```python
NAME = "my_plugin"
DESCRIPTION = "Counts the runs"


def handle(app, method, parts, query, body):
    return {"runs": len(app.store.list_runs())}
```

`static/tab.js`
```js
export function mount(root, ctx) {
  const p = document.createElement('p');
  root.append(p);
  fetch('/api/x/my_plugin').then((r) => r.json()).then((d) => { p.textContent = `${d.runs} runs`; });
  return { unmount() { p.remove(); } };
}
```

Restart the workbench. The tab appears under *Investigate*.

Fields of your own in a run (plugin API 1.1): `schemas = ["my_plugin.schema:NAMESPACE"]` under `[provides]`, where `NAMESPACE` is an
`api.bundle.Namespace`: the paths you own, a check that returns `"path: problem"` lines, optionally a view (`run.view("my_ns")`). Require the
API with `api = ">=1.1,<2"`. A problem your check reports refuses the run; a crash in it only marks your plugin.
You cannot claim a field another namespace covers. Switching the plugin on or off reaches runs opened after that; restart the workbench
for runs already open.

Data for a kernel feature (plugin API 1.1): `[provides.data] <name> = "package.module"` names a module the kernel reads with `plugins.registry().data_module(<name>)` (first plugin that is on wins). The core never imports the module; `integ.ref` uses it for its config registry, loss profiles, source kinds and the Run Control command table.

Optional: `needs = [...]` on a tab dims it for runs that lack something. Values: `temporal_memory`, `self_attention`,
`slot_groups`. The tab still opens, so it should handle such a run itself.

## Where plugins come from
| Source | How | Use |
|---|---|---|
| `builtin` | `backend/gtdebug_backend/builtin_plugins/<id>.toml` | the features of this repository |
| `workspace` | folder `integrations/<package>/` in the workspace (tracked in git) | the integrations of this repository (`gtwb_integ_ref`) |
| `installed` | Python package with an entry point in group `gtwb.plugins`; its value is the package name | sharing a plugin |
| `local` | folder `plugins/<package>/` in the workspace (not in git) | development, private plugins |

`workspace` and `local` folders are read by the same code (same link, name and shadow checks); `integrations/` comes first.
**One package, several plugins:** `plugin.toml` is the first manifest; every `plugin.d/*.toml` next to it is another
plugin of the same package (file name = plugin id, same rules, same package). `gtwb_integ_ref` has `plugin.toml`
(`integ.ref`) and `plugin.d/integ.mf_bridge.toml`. A package that is found both ways (the folder and its entry point,
e.g. an editable install) loads once, as `workspace`. A tab may be only an `id` when the frontend already has it.

**Packages:** `backend/pyproject.toml` builds `gtwb` (core, browser files, built-in manifests, console script `gtwb`),
`integrations/pyproject.toml` builds `gtwb-integ-ref` (depends on `gtwb`, declares the entry point). The core works
without the integration (synthetic runs; Run Control offers no commands, no MF tab, Training says no profile provider
exists): `tests/backend/test_core_alone.py`. The workspace root is `GTWB_WORKSPACE` (an existing absolute folder, read once at
start), else the checkout, else the current folder (`gtdebug_backend/workspace.py`).

A plugin package may also bring solutions: `solutions/<id>.toml` (`features/solutions.md`). Declare a setting that names a folder,
a program or a limit of the machine with `"locked": True`: then no solution can set it and it is not recorded with runs.

The first one to claim an id, a route or a tab keeps it; the later plugin is listed as broken and does not load.

## Switch off, find errors
- *Solution > Plugins*: the switch (setting `plugins.disabled`). Routes answer 404 at once; the tab goes after a page reload.
  `kernel.workbench`, `kernel.solution`, `task.det3d`, `integ.launcher` and `integ.ref` always stay on.
- *Diagnostics > extensions* lists every plugin that is switched off or broken, with the reason. The same data:
  `GET /api/plugins`.
- Settings and job kinds of a switched-off plugin stay declared, so stored values survive. Its code can therefore still
  be imported; to keep a plugin from running at all, remove its folder or uninstall its package.

## A new feature in this repository
1. Package `backend/gtdebug_backend/<name>/` and route module `ext/<name>.py`.
2. Manifest `builtin_plugins/<id>.toml` (file name = id). A tab needs only its id here; its text and module are in
   `frontend/js/tabs/registry.js`.
3. Update the pinned lists: routes, plugin count and setting modules in `tests/backend/test_plugins_builtin.py`, the layer of
   the package in `tests/backend/test_layers.py`. Both fail until manifest, route module, tab and layer agree.
