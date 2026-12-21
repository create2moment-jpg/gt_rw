"""Helper for the contract test: check an envelope and its result against the schema files of the package."""

from __future__ import annotations

from typing import Any

from sensor_state.contract import check, schema


def validate_result(env: dict[str, Any]) -> list[str]:
    errors = check(env, schema("envelope"))
    if env.get("ok") is True:
        errors += check(env["result"], schema(env["command"]), "$.result")
    return errors
