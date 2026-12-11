"""Configuration loading and bundled YAML resolution for EphysFlow."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

BUNDLED_CONFIG_DIR = Path(__file__).resolve().parent / "bundled_configs"


def bundled_config_path(name: str = "default.yaml") -> Path:
    candidate = BUNDLED_CONFIG_DIR / name
    if not candidate.is_file():
        raise FileNotFoundError(f"Bundled config not found: {candidate}")
    return candidate


_FREEFORM_MAPPING_SECTIONS: frozenset[str] = frozenset(
    {
        "lfp.bands",
        "lfp.band_presets",
        "project.extra",
    }
)


def _validate_user_config_keys(
    defaults: dict[str, Any],
    override: dict[str, Any],
    *,
    prefix: str = "",
) -> None:
    """Fail closed on unrecognized configuration keys (excluding freeform mapping sections)."""
    for key, value in override.items():
        dotted = f"{prefix}.{key}" if prefix else str(key)
        if key not in defaults:
            raise ValueError(
                f"Unknown configuration key {dotted!r}; allowed keys at "
                f"{prefix or '<root>'!r}: {sorted(defaults.keys())}"
            )
        if dotted in _FREEFORM_MAPPING_SECTIONS:
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"Configuration section {dotted!r} must be a mapping, got {type(value).__name__}")
            continue
        if isinstance(defaults[key], dict):
            if value is None:
                continue
            if not isinstance(value, dict):
                raise ValueError(f"Configuration section {dotted!r} must be a mapping, got {type(value).__name__}")
            _validate_user_config_keys(defaults[key], value, prefix=dotted)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(merged.get(key), dict):
            if value is None:
                continue
            if isinstance(value, dict):
                merged[key] = _deep_merge(merged[key], value)
                continue
        merged[key] = deepcopy(value)
    return merged


def resolve_config_path(
    path: str | Path | None,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Resolve a YAML config path deterministically without silently substituting bundled defaults.

    - `None` / blank string -> bundled `default.yaml`.
    - Absolute path -> must exist at that exact location (never falls back to bundled config).
    - Relative path with a directory component (e.g. `config/default.yaml`, `./custom.yaml`) ->
      resolved against `base_dir` (e.g. `project_dir`) when provided, else CWD; fails closed
      with `FileNotFoundError` if missing (NEVER falls back to `bundled_configs/<basename>`!).
    - Bare filename with no directory component (e.g. `default.yaml`) -> checked against
      `base_dir` (or CWD) first, then `bundled_configs/<name>`.
    """
    if path is None or not str(path).strip():
        return bundled_config_path("default.yaml")
    raw = str(path).strip()
    p = Path(raw).expanduser()
    has_dir_component = p.is_absolute() or len(p.parts) > 1 or "/" in raw or "\\" in raw
    if p.is_absolute():
        if p.is_file():
            return p.resolve()
        raise FileNotFoundError(f"Config file not found: {path}")
    if base_dir is not None:
        base_resolved = Path(base_dir).expanduser().resolve()
        cand = (base_resolved / p).resolve()
        if cand.is_file():
            return cand
        if has_dir_component:
            raise FileNotFoundError(
                f"Config file not found: {cand} (declared as {raw!r} relative to {base_resolved})"
            )
    else:
        if p.is_file():
            return p.resolve()
        if has_dir_component:
            raise FileNotFoundError(f"Config file not found: {path}")
    bundled = BUNDLED_CONFIG_DIR / p.name
    if bundled.is_file():
        return bundled.resolve()
    raise FileNotFoundError(f"Config file not found: {path}")


def load_config(
    path: str | Path | None = None,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Load default config merged with optional user YAML overrides."""
    defaults = yaml.safe_load(bundled_config_path("default.yaml").read_text(encoding="utf-8")) or {}
    if path is None:
        return defaults
    resolved = resolve_config_path(path, base_dir=base_dir)
    if resolved == bundled_config_path("default.yaml").resolve():
        return defaults
    raw_user_cfg = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    user_cfg = {} if raw_user_cfg is None else raw_user_cfg
    if not isinstance(user_cfg, dict):
        raise ValueError(f"Config YAML must be a mapping, got {type(user_cfg).__name__}")
    _validate_user_config_keys(defaults, user_cfg)
    merged = _deep_merge(defaults, user_cfg)
    # If user explicitly supplied lfp.bands, replace defaults instead of merging leftover default bands
    if isinstance(user_cfg.get("lfp"), dict) and "bands" in user_cfg["lfp"] and isinstance(user_cfg["lfp"]["bands"], dict):
        merged["lfp"]["bands"] = deepcopy(user_cfg["lfp"]["bands"])
    return merged
