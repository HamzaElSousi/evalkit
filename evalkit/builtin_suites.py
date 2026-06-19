"""Resolve built-in named suites that ship inside the package (e.g. red-team)."""

from __future__ import annotations

from pathlib import Path

_SUITE_DIR = Path(__file__).parent / "suites"

# name -> packaged filename
_BUILTIN = {
    "red-team": "red-team-base.yaml",
}


def builtin_names() -> list[str]:
    return sorted(_BUILTIN)


def resolve_builtin(name: str) -> Path | None:
    """Return the path to a packaged named suite, or None if the name is unknown."""
    filename = _BUILTIN.get(name)
    if filename is None:
        return None
    return _SUITE_DIR / filename
