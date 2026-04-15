"""Schema normalization and validation for structured resume output."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from jsonschema import Draft202012Validator

from resume_parser.config import ENTITY_KEYS, LIST_FIELDS, SINGLE_VALUE_FIELDS


SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "resume_schema.json"


def load_schema() -> Dict[str, Any]:
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        text = str(value).strip()
        return text if text else None
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    return None


def _normalize_list(value: Any) -> List[str] | None:
    if value is None:
        return None

    values: List[str] = []
    if isinstance(value, list):
        for item in value:
            normalized = _normalize_string(item)
            if normalized:
                values.append(normalized)
    else:
        normalized = _normalize_string(value)
        if normalized:
            values.append(normalized)

    if not values:
        return None

    deduped: List[str] = []
    seen = set()
    for item in values:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def normalize_output(candidate: Dict[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for field in ENTITY_KEYS:
        raw_value = candidate.get(field)
        if field in SINGLE_VALUE_FIELDS:
            normalized[field] = _normalize_string(raw_value)
        elif field in LIST_FIELDS:
            normalized[field] = _normalize_list(raw_value)
        else:
            normalized[field] = None
    return normalized


def validate_output(candidate: Dict[str, Any]) -> Tuple[bool, List[str]]:
    schema = load_schema()
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(candidate), key=lambda e: e.path)
    if not errors:
        return True, []

    messages = []
    for err in errors:
        path = ".".join(str(x) for x in err.path) or "root"
        messages.append(f"{path}: {err.message}")
    return False, messages
