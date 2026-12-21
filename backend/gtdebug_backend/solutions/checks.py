"""What is wrong with the active configuration, and the fix of each problem (PRODUCT_ARCHITECTURE §5.2).

A :class:`Problem` cannot be made without a :class:`Fix`: everything found here is fixable in the GUI. The browser sends back
only the id of a problem; :func:`apply` finds the problem again and runs its own fix, so a request never names an action.
"""
from __future__ import annotations

import difflib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from . import model as M
from .files import Entry, SolutionFiles

if TYPE_CHECKING:
    from ..plugins import PluginRegistry
    from ..settings.registry import SettingsRegistry

ACTIVE = "solution.active"
DISABLED = "plugins.disabled"


class FixError(ValueError):
    """The fix could not be applied; the message says why."""


@dataclass(frozen=True)
class Fix:
    """``label`` is the text of the button. Either ``run`` (done here) or ``tab`` (the browser opens that tab)."""
    label: str
    run: Callable[[], None] | None = None
    tab: str = ""

    def __post_init__(self) -> None:
        if not self.label or (self.run is None) == (not self.tab):
            raise ValueError("a fix needs a label and either run or tab")


@dataclass(frozen=True)
class Problem:
    id: str                   # stable while the problem exists
    message: str
    fix: Fix
    severity: str = "error"   # error: a value or plugin is not used | warn

    def public(self) -> dict[str, Any]:
        return {"id": self.id, "message": self.message, "severity": self.severity,
                "fix": {"label": self.fix.label, "tab": self.fix.tab or None}}


class Checker:
    def __init__(self, settings: SettingsRegistry, plugins: PluginRegistry, files: SolutionFiles):
        self.settings, self.plugins, self.files = settings, plugins, files

    # ------------------------------------------------------------------ finding
    def problems(self) -> list[Problem]:
        active = self.settings.active_solution()
        entry = self.files.get(active) if active else None
        out: list[Problem] = []
        if active and entry is None:
            out.append(Problem("active:missing", f"The active solution {active!r} does not exist.", self._deactivate()))
        elif entry is not None and entry.solution is None:
            out.append(Problem("active:broken", f"The active solution {active!r} is not usable: {entry.error}", self._deactivate()))
        elif entry is not None and entry.solution is not None:
            needs = self._required(entry, entry.solution)
            out += needs + self._config(entry, entry.solution, unknown=not needs)
        return out + self._files(entry) + self._plugins()

    def _deactivate(self) -> Fix:
        return Fix("Use no solution", lambda: self.activate(""))

    def _config(self, entry: Entry, sol: M.Solution, unknown: bool) -> list[Problem]:
        """``unknown`` False: a needed plugin is missing, so a key nobody declares may be its own; say nothing about those yet."""
        schema, rows = self.settings.schema(), self.settings.resolve()
        out = []
        for key in sol.config:
            if key in schema:
                why = (rows[key].get("problems") or {}).get("solution")
                if why:
                    out.append(Problem(f"value:{key}", f"{key}: {why}. The solution's value is not used.",
                                       Fix("Remove it from the solution", lambda k=key: self._edit(entry, sol, k, None))))
                continue
            if not unknown or self.settings.client_registered_at is None:
                continue         # may be a browser setting: known once a page has connected
            settable = [k for k, s in schema.items() if not s.locked and k not in sol.config]
            near = difflib.get_close_matches(key, settable, n=1, cutoff=0.75)
            fix = Fix(f"Rename to {near[0]}", lambda k=key, n=near: self._edit(entry, sol, k, n[0])) if near else \
                Fix("Remove it from the solution", lambda k=key: self._edit(entry, sol, k, None))
            hint = f" Did you mean {near[0]}?" if near else ""
            out.append(Problem(f"unknown:{key}", f"{key}: no such setting.{hint}", fix))
        return out

    def _required(self, entry: Entry, sol: M.Solution) -> list[Problem]:
        rows = self._rows()
        out = []
        for pid in sol.plugins:
            row = rows.get(pid)
            if row is not None and row["usable"]:
                continue
            if row is not None and row["state"] == "disabled":
                out.append(Problem(f"needs:{pid}", f"The solution needs the plugin {pid}, which is switched off.",
                                   Fix("Switch it on", lambda p=pid: self.switch(p, True))))
                continue
            why = "is not installed" if row is None else f"is not usable: {row['reason']}"
            out.append(Problem(f"needs:{pid}", f"The solution needs the plugin {pid}, which {why}.",
                               Fix("Drop this requirement", lambda p=pid: self._write(entry, replace(
                                   sol, plugins=tuple(x for x in sol.plugins if x != p))))))
        return out

    def _files(self, active: Entry | None) -> list[Problem]:
        out = []
        for e in self.files.entries():
            if e.solution is not None or e == active:
                continue
            fix = Fix("Set the file aside", lambda x=e: self._set_aside(x)) if e.origin == "user" else \
                Fix("Open Diagnostics", tab="diagnostics")      # a bad optional file is no reason to switch its plugin off
            out.append(Problem(f"file:{e.origin}:{e.plugin}:{e.path.name}", f"Solution file {e.path.name}: {e.error}", fix, "warn"))
        return out

    def _plugins(self) -> list[Problem]:
        out = []
        valid = {p.id for p, _m in self.plugins.valid()}
        for p in self.plugins.available():
            if p["state"] != "error":
                continue
            twin = not p["usable"] and p["id"] in valid       # switching this id off would hit the working plugin of that id
            fix = Fix("Open Diagnostics", tab="diagnostics") if p.get("required") or twin else \
                Fix("Switch it off", lambda i=p["id"]: self.switch(i, False))
            out.append(Problem(f"plugin:{p['id']}", f"Plugin {p['id']}: {p['reason']}", fix))
        for pid in self.plugins.ignored_ids():
            out.append(Problem(f"ignored:{pid}", f"{pid!r} is listed as switched off, but there is no such plugin or it cannot be switched off.",
                               Fix("Remove it from the list", lambda i=pid: self.switch(i, True)), "warn"))
        return out

    # ------------------------------------------------------------------ changing
    def apply(self, problem_id: str) -> None:
        """Run the fix of one problem; :class:`FixError` when it is gone, needs a tab, or is still there afterwards."""
        hit = next((p for p in self.problems() if p.id == problem_id), None)
        if hit is None:
            raise FixError("this problem no longer exists; reload the page")
        if hit.fix.run is None:
            raise FixError(f"open the tab {hit.fix.tab} to fix this")
        hit.fix.run()
        left = next((p for p in self.problems() if p.id == problem_id), None)
        if left is not None:
            raise FixError(f"still there after the fix: {left.message}")

    def _check_env(self, key: str) -> None:
        """An environment variable wins over what the GUI writes: say so instead of writing without effect."""
        row = self.settings.resolve()[key]
        if row["source"] == "env":
            raise FixError(f"{key} is set by the environment variable {row['layers'].get('env_var')} of the backend; it wins over the GUI")

    def _set(self, key: str, value: Any) -> None:
        self._check_env(key)
        below = self.settings.resolve()[key]["layers"]
        if value == below.get("solution", below["default"]):
            self.settings.reset(keys=[key])          # nothing of the user's own left to say
        else:
            self.settings.set_values({key: value})

    def activate(self, sid: str) -> None:
        if sid:
            e = self.files.get(sid)
            if e is None or e.solution is None:
                raise FixError(f"no usable solution {sid[:M.MAX_ID]!r}")
        self._set(ACTIVE, sid)

    def _off(self) -> list[str]:
        return list(self.settings.get(DISABLED, []))

    def _rows(self) -> dict[str, dict[str, Any]]:
        """Plugin id -> its row; of two plugins with one id the working one."""
        out: dict[str, dict[str, Any]] = {}
        for p in self.plugins.available():
            if p["id"] not in out or p["usable"]:
                out[p["id"]] = p
        return out

    def switch(self, pid: str, on: bool) -> None:
        """Switch a plugin on, with what it needs, or off (setting ``plugins.disabled``). Switching on also drops an id without
        effect."""
        off = self._off()
        if on:
            manifests = {p.id: m for p, m in self.plugins.valid()}
            todo, needed = [pid], set()
            while todo:
                x = todo.pop()
                if x in needed:
                    continue
                needed.add(x)
                m = manifests.get(x)
                if m is None:
                    continue
                todo += m.requires_plugins
                for cap in m.requires_capabilities:
                    by = [i for i, o in manifests.items() if cap in o.capabilities]
                    if by and all(i in off for i in by):
                        todo.append(by[0])
            off = [x for x in off if x not in needed]
        else:
            off, row = [x for x in off if x != pid], self._rows().get(pid)
            if row is None:
                raise FixError(f"no plugin {pid[:80]!r}")
            if row.get("required"):
                raise FixError(f"the workbench cannot run without {pid}")
            off.append(pid)
        self._set(DISABLED, off)

    def remove(self, sid: str) -> None:
        """Take a user solution out of the list; when it is the active one, none is active afterwards."""
        entry = self.files.get(sid)
        if entry is None or entry.origin != "user":
            raise FixError(f"you have no solution {sid[:M.MAX_ID]!r}")
        self._set_aside(entry)

    def _set_aside(self, entry: Entry) -> None:
        active = entry.solution is not None and entry.id == self.settings.active_solution()
        if active:
            self._check_env(ACTIVE)
        self.files.set_aside(entry)
        self.settings.invalidate()
        if active:
            self.activate("")

    def _write(self, entry: Entry, sol: M.Solution) -> None:
        """Save a changed solution. One that is not the user's own is copied first and the copy becomes the active one."""
        if entry.origin == "user":
            self.files.save(sol, overwrite=True)
        else:
            sol = replace(sol, id=self.files.free_id(sol.id), title=f"{sol.title[:90]} (my copy)")
            self._check_env(ACTIVE)
            self.files.save(sol)
            self.activate(sol.id)
        self.settings.invalidate()

    def _edit(self, entry: Entry, sol: M.Solution, key: str, rename: str | None) -> None:
        cfg = {(rename if k == key and rename else k): v for k, v in sol.config.items() if k != key or rename}
        self._write(entry, replace(sol, config=cfg))

    def capture_current(self, sid: str, title: str, description: str) -> None:
        """Save what is set now as a user solution: every value a solution may hold that is not the built-in or hardware default."""
        if self.settings.client_registered_at is None:
            raise FixError("the display settings of the browser are not known yet, they would be missing: reload the page and save again")
        rows, schema = self.settings.resolve(), self.settings.schema()
        config = {k: r["value"] for k, r in rows.items()
                  if not schema[k].locked and r["source"] not in ("default", "hardware") and r["value"] is not None}
        cur = self.files.get(self.settings.active_solution())
        needs = cur.solution.plugins if cur is not None and cur.solution is not None else \
            tuple(p.id for p in self.plugins.enabled() if p.origin != "builtin")
        self.files.save(M.validate(sid, {"title": title, "description": description, "plugins": needs}, config))
        self.settings.invalidate()
