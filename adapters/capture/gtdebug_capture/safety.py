"""Isolation guards for running the capture next to the read-only reference project (stdlib only).

Rules enforced here (PROJECT_RULES.md sections 1-3):
- the reference path is read from ``config/reference_project.toml``, never hard-coded;
- no output, cache or temp directory may resolve inside the reference;
- bytecode writing is disabled before any reference module is imported;
- every cache/temp/output location the stack might touch is redirected into the run directory.
"""

from __future__ import annotations

import os
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_RELPATH = Path("config") / "reference_project.toml"


class SafetyError(RuntimeError):
    """Raised when an operation would violate reference isolation."""


def find_workspace_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: this file) to the directory holding config/reference_project.toml."""
    here = (start or Path(__file__)).resolve()
    for cand in [here, *here.parents]:
        if (cand / CONFIG_RELPATH).is_file():
            return cand
    raise SafetyError(f"cannot locate workspace root ({CONFIG_RELPATH}) above {here}")


def load_reference_config(workspace_root: Path) -> dict:
    """config/reference_project.toml; config/reference_project.local.toml (git-ignored, per machine) overrides
    [reference] keys, e.g. the Linux path of the reference checkout."""
    with open(workspace_root / CONFIG_RELPATH, "rb") as fh:
        cfg = tomllib.load(fh)
    local = (workspace_root / CONFIG_RELPATH).with_name("reference_project.local.toml")
    if local.is_file():
        with open(local, "rb") as fh:
            cfg.setdefault("reference", {}).update(tomllib.load(fh).get("reference") or {})
    return cfg


REFERENCE_ENV_VAR = "GTDEBUG_REFERENCE_PATH"


def reference_path(workspace_root: Path) -> Path:
    """Reference path from config/reference_project.toml.

    On the GPU machine the reference checkout usually lives at another (Linux) path. If the configured path does
    not exist on this machine, ``$GTDEBUG_REFERENCE_PATH`` must name the local read-only checkout; it is then used
    for all isolation checks. If neither exists the run is refused.
    """
    cfg = load_reference_config(workspace_root)
    raw = str((cfg.get("reference") or {}).get("path") or "")
    configured = Path(raw) if raw else None  # empty = not configured (never Path(""), which is the cwd)
    if configured is not None and configured.exists():
        return configured
    override = os.environ.get(REFERENCE_ENV_VAR)
    if override and Path(override).exists():
        return Path(override)
    if configured is None:
        raise SafetyError("the reference path is not configured: set [reference] path in config/reference_project.local.toml (git-ignored; see the .example) or $GTDEBUG_REFERENCE_PATH")
    raise SafetyError(
        f"configured reference path {configured} does not exist here; set ${REFERENCE_ENV_VAR} to the local "
        "read-only reference checkout"
    )


INTEGRATED_CONFIG = "gtdebug.toml"
OUTPUT_ROOT_ENV_VAR = "GTDEBUG_OUTPUT_ROOT"


@dataclass(frozen=True)
class Layout:
    """Where the adapter runs from and what it protects.

    ``workspace`` mode: the package sits in the GT_Research_Workspace (config/reference_project.toml above it).
    ``integrated`` mode: the package was delivered into the GT project by the integration patch and sits in
    ``<project>/gt_workbench/`` next to ``gtdebug.toml``. The project is then the protected tree, and every output
    goes below ``output_root``, which must lie outside the project.
    """

    mode: str
    output_root: Path         # runs go to <output_root>/artifacts/runs/<run_id>; all outputs must be inside it
    reference: Path           # never written to
    config_root: Path | None  # workspace root (integrity baselines); None in integrated mode


def resolve_layout(start: Path | None = None) -> Layout:
    """Find the nearest workspace config or integrated config above ``start`` (default: this file)."""
    here = (start or Path(__file__)).resolve()
    for cand in [here, *here.parents]:
        if (cand / CONFIG_RELPATH).is_file():
            return Layout("workspace", cand, reference_path(cand), cand)
        if (cand / INTEGRATED_CONFIG).is_file():
            return integrated_layout(cand / INTEGRATED_CONFIG)
    raise SafetyError(f"no {CONFIG_RELPATH} or {INTEGRATED_CONFIG} above {here}")


def integrated_layout(config_file: Path) -> Layout:
    with open(config_file, "rb") as fh:
        cfg = tomllib.load(fh)
    project = (config_file.parent / cfg.get("project", {}).get("root", "..")).resolve()
    out = os.environ.get(OUTPUT_ROOT_ENV_VAR) or cfg.get("output", {}).get("root")
    if not out:
        raise SafetyError(f"set [output] root in {config_file} or ${OUTPUT_ROOT_ENV_VAR}")
    out_path = Path(os.path.expanduser(out))
    if not out_path.is_absolute():
        raise SafetyError(f"output root must be an absolute path (or start with ~): {out}")
    out_path = out_path.resolve()
    if is_inside(out_path, project) or is_inside(project, out_path):
        raise SafetyError(f"output root {out_path} must lie outside the project {project}")
    return Layout("integrated", out_path, project, None)


def assert_not_inside_any(path: Path | str, roots: list[Path | str], what: str = "output") -> None:
    for root in roots:
        if root and is_inside(path, root):
            raise SafetyError(f"{what} {path} lies inside {root} (reference source dir on sys.path)")


def _norm(p: Path | str) -> str:
    # resolve() follows symlinks/junctions; normcase makes the check case-insensitive on Windows.
    return os.path.normcase(os.path.abspath(os.path.realpath(str(p))))


def is_inside(path: Path | str, root: Path | str) -> bool:
    """True if ``path`` equals ``root`` or lies below it (after resolving links)."""
    p, r = _norm(path), _norm(root)
    if p == r:
        return True
    r_sep = r if r.endswith(os.sep) else r + os.sep
    return p.startswith(r_sep)


def assert_output_allowed(
    out_dir: Path | str,
    *,
    reference: Path | str,
    workspace_root: Path | str | None = None,
    require_inside_workspace: bool = True,
) -> Path:
    """Refuse output inside the reference; by default also require it to be inside the workspace."""
    out = Path(out_dir)
    if is_inside(out, reference):
        raise SafetyError(f"refusing to write inside the read-only reference project: {out}")
    if is_inside(reference, out):
        raise SafetyError(f"output dir {out} contains the reference project; refusing")
    if require_inside_workspace:
        if workspace_root is None:
            raise SafetyError("workspace_root is required when require_inside_workspace=True")
        if not is_inside(out, workspace_root):
            raise SafetyError(f"output dir {out} is outside the workspace {workspace_root}")
    return out


def assert_cwd_outside_reference(reference: Path | str) -> None:
    if is_inside(Path.cwd(), reference):
        raise SafetyError(f"current working directory {Path.cwd()} is inside the reference project")


# Environment variables pointing caches / temp / tool output somewhere. Values are subdirs of <run>/_env.
_REDIRECTED_DIRS = {
    "TMPDIR": "tmp",
    "TMP": "tmp",
    "TEMP": "tmp",
    "TORCH_HOME": "torch_home",
    "HF_HOME": "hf_home",
    "XDG_CACHE_HOME": "xdg_cache",
    "MPLCONFIGDIR": "mplconfig",
    "TRITON_CACHE_DIR": "triton_cache",
    "TORCHINDUCTOR_CACHE_DIR": "inductor_cache",
    "CUDA_CACHE_PATH": "cuda_cache",
    "NUMBA_CACHE_DIR": "numba_cache",
    "PYTHONPYCACHEPREFIX": "pycache",
    "WANDB_DIR": "wandb",
    "MLFLOW_TRACKING_DIR": "mlflow",
    "HYDRA_RUN_DIR": "hydra",
    "LIGHTNING_LOGS_DIR": "lightning_logs",
}
_FIXED_ENV = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "WANDB_MODE": "disabled",
    "HYDRA_FULL_ERROR": "1",
}


def isolated_environment(run_dir: Path | str) -> dict[str, str]:
    """Compute (not apply) the environment redirection for a run directory."""
    env_root = Path(run_dir) / "_env"
    env = {k: str(env_root / sub) for k, sub in _REDIRECTED_DIRS.items()}
    env.update(_FIXED_ENV)
    return env


def tracer_environment(run_dir: Path | str, tags: str) -> dict[str, str]:
    """Env vars enabling the reference TRACE() tracer with output inside the run dir.

    ``tags`` follows introspection_tracer.py:83-106 ("+a,b", "-a", "all"). Using a tag that no TRACE() call
    uses (e.g. "+gtdebug_none") activates the tracer (so ``need_weights=is_tracer_active()`` in
    transformer.py:174 returns head-averaged self-attention to our hooks) without writing any HDF5 data.
    """
    return {
        "INTROSPECTION_OUTPUT_DIR": str(Path(run_dir) / "introspection"),
        "INTROSPECTION_TAGS": tags,
        "INTROSPECTION_TIMEOUT": "1.0",
    }


def apply_isolation(
    run_dir: Path | str,
    *,
    reference: Path | str,
    workspace_root: Path | str,
    extra_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Apply all isolation measures to the current process. Call BEFORE importing torch or reference code."""
    run_dir = assert_output_allowed(run_dir, reference=reference, workspace_root=workspace_root)
    assert_cwd_outside_reference(reference)
    sys.dont_write_bytecode = True
    env = isolated_environment(run_dir)
    if extra_env:
        env.update(extra_env)
    for key, value in env.items():
        if key in _FIXED_ENV or key in ("INTROSPECTION_TAGS", "INTROSPECTION_TIMEOUT"):
            continue
        assert_output_allowed(value, reference=reference, workspace_root=workspace_root)
        Path(value).mkdir(parents=True, exist_ok=True)
    os.environ.update(env)
    tempfile.tempdir = env["TMPDIR"]
    return env


def assert_bytecode_disabled() -> None:
    """Sanity check after imports: bytecode writing is still off."""
    if not sys.dont_write_bytecode:
        raise SafetyError("sys.dont_write_bytecode was re-enabled after import")
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        raise SafetyError("PYTHONDONTWRITEBYTECODE is not set")
