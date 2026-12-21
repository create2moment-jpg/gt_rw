"""gtdebug_backend: stdlib-only analysis backend for the GT Observability Workbench.

Contract: schemas/README.md (artifact schema 1.x and HTTP API v1).
"""

__version__ = "1.1.0"
SCHEMA_NAME = "gtdebug.artifact"
SUPPORTED_SCHEMA_MAJOR = 1
SUPPORTED_SCHEMA_VERSIONS = [f"1.{n}" for n in range(6)]   # the documented minors; a later 1.x opens too
SCHEMA_VERSION = "1.5.0"  # newest documented schema (schemas/README.md)
