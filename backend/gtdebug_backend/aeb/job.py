"""Job kinds of the AEB surrogate (W32 item 3): the report of one run (``aeb``) and the screening over several runs
(``aeb_screen``). Kinds are :class:`~..jobs.core.Spec` subclasses; :data:`JOB_KINDS` lists them and ``jobs/registry.py``
collects them. Nothing outside the aeb package imports this module except the extension (ext/aeb.py) and the registry.
"""
from __future__ import annotations

from typing import Any

from ..jobs.core import Spec, Unit, run_signature
from ..resources import persist as PS
from ..store import Run

AEB_MODULES = ("gtdebug_backend.aeb.*", "gtdebug_backend.tracks", "gtdebug_backend.fov", "gtdebug_backend.lineage",
               "gtdebug_backend.evidence.extraction")
AEB_PLUGIN = "surrogate/1"     # identity of the AEB function in the cache keys (a plugin changes it)
P_AEB = PS.producer("jobs.aeb", "1", AEB_MODULES, ram_caches=("jobs.results",),
                    description="AEB surrogate report of one run (background job result; one unit per sequence)")
P_AEB_SCREEN = PS.producer("jobs.aeb_screen", "1", AEB_MODULES, ram_caches=("jobs.results",),
                           description="AEB surrogate screening over several runs (one unit per run)")


class AebSpec(Spec):
    """The AEB surrogate report of one run (aeb/report.py): one unit per sequence, merged into the run report. The key is the
    run signature, the GT mode, the profile (canonical parameters), the resolved expectations and the plugin identity; the
    result lives in the persistent cache only, never in the bundle."""
    kind = "aeb"

    def __init__(self, run: Run, params: Any, run_setting: Any = None, rules: list | None = None,
                 sidecar: Any = None, gt: str = "auto") -> None:
        from . import expectations as EX
        from . import report as RP
        self.seqs = list(run.seq_frames)
        self.aeb_params, self.run_setting, self.rules, self.sidecar, self.gt = params, run_setting, rules, sidecar, gt
        self.expects = RP.expectations_for(run, self.seqs, run_setting, rules, sidecar)
        key = PS.content_key(P_AEB, [run_signature(run), gt, AEB_PLUGIN],
                             [params.canonical(), EX.digest(self.expects)])
        super().__init__(run, P_AEB, key, [Unit(q, q, None) for q in self.seqs],
                         {"profile": params.name, "profile_key8": params.key8(), "gt": gt, "plugin": AEB_PLUGIN})

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..guard import pace
        from ..stages import stage
        from . import report as RP
        out = []
        for u in units:
            pace(frames=f"aeb {u.id}")
            with stage("compute", f"aeb surrogate {u.id}"):
                out.append(RP.run_report(self.run, self.aeb_params, run_setting=self.run_setting, rules=self.rules,
                                         sidecar=self.sidecar, gt=self.gt, seqs=[str(u.seq)]))
        return out

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from . import report as RP
        return RP.merge_parts(self.run, self.aeb_params, [values[u.id] for u in self.units], self.seqs, self.gt,
                              run_signature(self.run))


class AebScreenSpec(Spec):
    """Screening: the AEB surrogate over several runs (one unit per run; a run that cannot be simulated is reported in
    ``errors``, not fatal). The result is :func:`aeb.screen.screen_document`."""
    kind = "aeb_screen"

    def __init__(self, store: Any, run_keys: list[str], params: Any, run_setting: Any = None, rules: list | None = None,
                 gt: str = "auto", expect_label: str = "", include_coarse: bool = False) -> None:
        from . import expectations as EX
        from . import report as RP
        self.store, self.run_keys = store, list(run_keys)
        self.aeb_params, self.run_setting, self.rules, self.gt, self.expect_label = params, run_setting, rules, gt, expect_label
        self.include_coarse = include_coarse
        runs = [store.get(k) for k in self.run_keys]
        ident = [[r.key, run_signature(r), EX.digest(RP.expectations_for(r, list(r.seq_frames), run_setting, rules))]
                 for r in runs]
        key = PS.content_key(P_AEB_SCREEN, [ident, gt, AEB_PLUGIN, include_coarse], [params.canonical()])
        super().__init__(None, P_AEB_SCREEN, key, [Unit(k, k, None) for k in self.run_keys],
                         {"runs": len(self.run_keys), "profile": params.name, "profile_key8": params.key8(), "gt": gt,
                          "plugin": AEB_PLUGIN}, runs=self.run_keys)

    def persist_chunk(self, value: Any) -> bool:
        return not (isinstance(value, dict) and "error" in value)

    def compute(self, units: list[Unit]) -> list[Any]:
        from ..guard import pace
        from ..stages import stage
        from . import report as RP
        out: list[Any] = []
        for u in units:
            pace(frames=f"aeb screen {u.id}")
            try:
                run = self.store.get(u.id)
                with stage("compute", f"aeb surrogate {u.id}"):
                    out.append(RP.run_report(run, self.aeb_params, run_setting=self.run_setting, rules=self.rules,
                                             gt=self.gt, run_signature=run_signature(run), include_coarse=self.include_coarse))
            except Exception as e:      # one malformed bundle (any error, e.g. a TypeError in the frames) must not stop the screening
                out.append({"run": u.id, "error": f"{type(e).__name__}: {e}"})
        return out

    def merge(self, values: dict[str, Any], sources: dict[str, str]) -> Any:
        from . import screen as SC
        vals = [values[u.id] for u in self.units]
        return SC.screen_document([v for v in vals if "error" not in v], [v for v in vals if "error" in v],
                                  profile={"name": self.aeb_params.name, "key8": self.aeb_params.key8(),
                                           "description": self.aeb_params.description, "label": self.aeb_params.label()},
                                  expect=self.expect_label, include_coarse=self.include_coarse)


JOB_KINDS: list[type[Spec]] = [AebSpec, AebScreenSpec]
