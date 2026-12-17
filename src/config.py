"""
Central path configuration for the VIIRS fire classifier pipeline.

All file-system locations live in a YAML file instead of being hardcoded in
the scripts. By default this is `configs/paths.yaml` (git-ignored); copy
`configs/paths.example.yaml` to that name and edit it for your machine.
Set the environment variable VIIRS_PATHS_CONFIG to use a different file.

Relative paths in the YAML are resolved against the repository root.
"""

import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = Path(os.environ.get("VIIRS_PATHS_CONFIG", REPO_ROOT / "configs" / "paths.yaml"))


def _load_config() -> dict:
    if not CONFIG_FILE.exists():
        raise FileNotFoundError(
            f"Path config not found: {CONFIG_FILE}\n"
            "Copy configs/paths.example.yaml to configs/paths.yaml and edit it, "
            "or set VIIRS_PATHS_CONFIG to point at your own YAML file."
        )
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


_CFG = _load_config()


def _resolve(value) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def path(key: str) -> Path:
    """Return a single configured path."""
    if key not in _CFG or _CFG[key] is None:
        raise KeyError(f"'{key}' is not set in {CONFIG_FILE}")
    return _resolve(_CFG[key])


def paths(key: str) -> list:
    """Return a configured list of paths."""
    if key not in _CFG or _CFG[key] is None:
        raise KeyError(f"'{key}' is not set in {CONFIG_FILE}")
    return [_resolve(v) for v in _CFG[key]]
