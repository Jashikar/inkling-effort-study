"""Load configs/study.yaml and fingerprint the parts that affect requests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from .client import ModelSettings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "study.yaml"
DATA_DIR = PROJECT_ROOT / "data"
RUNS_DIR = PROJECT_ROOT / "runs"
SCORES_DIR = PROJECT_ROOT / "scores"

REQUEST_FIELDS = ("model", "temperature", "max_tokens", "provider", "efforts")


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the study config."""
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def model_settings(config: dict[str, Any]) -> ModelSettings:
    """Build the request settings shared by every effort level."""
    provider = config.get("provider") or {}
    return ModelSettings(
        model=config["model"],
        temperature=float(config["temperature"]),
        max_tokens=int(config["max_tokens"]),
        timeout_s=float(config["timeout_s"]),
        provider_order=list(provider.get("order") or []),
        allow_fallbacks=bool(provider.get("allow_fallbacks", False)),
    )


def request_fingerprint(config: dict[str, Any]) -> str:
    """Hash only the settings that change what gets sent, so a run can't mix configs."""
    subset = {k: config.get(k) for k in REQUEST_FIELDS}
    canonical = json.dumps(subset, sort_keys=True)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
