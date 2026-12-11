"""Scenario pack loader decoupling business personas/assets from core runtime.

Scenarios live under ``config/scenarios/<name>/scenario.json`` and are selected
via ``OVA_SCENARIO`` (default: ``generic``). Non-showroom scenarios do not load
any pre-recorded exhibit WAVs unless they explicitly declare ``solutions_config``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from ova.lang import normalise as normalise_lang

DEFAULT_SCENARIO = "generic"
_DISABLE_TOKENS = {"", "0", "none", "off", "false"}


def project_root() -> Path:
    return Path(os.getenv("OVA_HOME", Path.cwd()))


def _resolve_path(value: str | os.PathLike, base: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def active_scenario_name(name: str | None = None) -> str:
    raw = name if name is not None else os.getenv("OVA_SCENARIO", DEFAULT_SCENARIO)
    cleaned = str(raw or "").strip()
    return cleaned or DEFAULT_SCENARIO


def scenario_file(name: str | None = None) -> Path:
    selected = active_scenario_name(name)
    root = project_root()
    if selected.endswith(".json") or "/" in selected or "\\" in selected:
        return _resolve_path(selected, root)
    return root / "config" / "scenarios" / selected / "scenario.json"


def load_scenario(name: str | None = None) -> dict:
    path = scenario_file(name)
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def scenario_defaults(name: str | None = None) -> dict:
    defaults = load_scenario(name).get("defaults")
    return dict(defaults) if isinstance(defaults, dict) else {}


def scenario_prompt(lang: str | None = None, name: str | None = None) -> str | None:
    data = load_scenario(name)
    key = "system_prompt_en" if normalise_lang(lang) == "en" else "system_prompt_zh"
    val = data.get(key)
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def scenario_glm_persona(name: str | None = None) -> str | None:
    val = load_scenario(name).get("glm_voice_persona")
    return str(val).strip() if isinstance(val, str) and val.strip() else None


def scenario_solutions_config(name: str | None = None) -> Path | None:
    """Resolve optional pre-recorded intros config path, or None when disabled."""
    if "OVA_SOLUTIONS_CONFIG" in os.environ:
        env_val = os.environ["OVA_SOLUTIONS_CONFIG"].strip()
        if env_val.lower() in _DISABLE_TOKENS:
            return None
        return _resolve_path(env_val, project_root())

    data = load_scenario(name)
    rel = data.get("solutions_config")
    if not isinstance(rel, str) or rel.strip().lower() in _DISABLE_TOKENS:
        return None
    root = project_root()
    candidate = _resolve_path(rel.strip(), root)
    if candidate.is_file():
        return candidate
    return _resolve_path(rel.strip(), scenario_file(name).parent)
