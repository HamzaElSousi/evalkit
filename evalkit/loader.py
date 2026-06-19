"""Load and validate a suite YAML file into a Suite model.

A malformed suite is the most common user error, so every failure path here
raises ConfigError with a human-readable message — never a raw pydantic dump.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import ValidationError

from evalkit.models import ConfigError, Suite


def load_suite(path: str | Path) -> Suite:
    """Parse a suite YAML file into a validated Suite model."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Suite file not found: {p}")

    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Suite YAML is not valid: {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(
            f"Suite file must contain a YAML mapping at the top level, "
            f"got {type(raw).__name__}."
        )

    return load_suite_dict(raw, source=str(p))


def load_suite_dict(raw: dict, source: str = "<dict>") -> Suite:
    """Validate an already-parsed mapping into a Suite (used by tests and the CLI)."""
    try:
        return Suite.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc, source)) from exc


def _format_validation_error(exc: ValidationError, source: str) -> str:
    lines = [f"Invalid suite '{source}':"]
    for err in exc.errors():
        loc = ".".join(str(x) for x in err["loc"]) or "(root)"
        lines.append(f"  - {loc}: {err['msg']}")
    return "\n".join(lines)
