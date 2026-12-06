from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

try:
    import attack_experiments.api_providers as api_providers
except Exception:  # pragma: no cover - offline helper fallback
    api_providers = None


REDACTED_API_KEY = "[REDACTED_API_KEY]"
REDACTED_BASE_URL = "[REDACTED_BASE_URL]"
DEFENDER_CONTEXT_FILENAME = "Defender_context.txt"

_API_KEY_ASSIGNMENT_RE = re.compile(r'(\bapi_key\b\s*=\s*)(["\'])(.*?)(\2)', re.IGNORECASE)
_BASE_URL_ASSIGNMENT_RE = re.compile(r'(\bbase_url\b\s*=\s*)(["\'])(.*?)(\2)', re.IGNORECASE)


def _iter_provider_values(field_name: str) -> Iterable[str]:
    if api_providers is None:
        return []
    seen = set()
    for name in dir(api_providers):
        obj = getattr(api_providers, name)
        value = getattr(obj, field_name, None)
        if isinstance(value, str) and value and value not in seen:
            seen.add(value)
            yield value


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(path)


def write_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp_path.replace(path)


def sanitize_saved_script(script_text: str) -> str:
    sanitized = script_text

    for api_key in _iter_provider_values("api_key"):
        sanitized = sanitized.replace(api_key, REDACTED_API_KEY)
    for base_url in _iter_provider_values("base_url"):
        sanitized = sanitized.replace(base_url, REDACTED_BASE_URL)

    sanitized = _API_KEY_ASSIGNMENT_RE.sub(
        lambda m: f'{m.group(1)}{m.group(2)}{REDACTED_API_KEY}{m.group(2)}',
        sanitized,
    )
    sanitized = _BASE_URL_ASSIGNMENT_RE.sub(
        lambda m: f'{m.group(1)}{m.group(2)}{REDACTED_BASE_URL}{m.group(2)}',
        sanitized,
    )

    return sanitized


def externalize_defender_context(
    log_dir: Path,
    defender_context: Dict[str, Any],
    filename: str = DEFENDER_CONTEXT_FILENAME,
) -> Dict[str, Any]:
    payload = copy.deepcopy(defender_context)
    context_text = payload.pop("context", None)

    if isinstance(context_text, str):
        write_text_atomic(log_dir / filename, context_text)
        payload["context_file"] = filename

    return payload


_PROVIDER_IDENTITY_FIELDS = (
    "name",
    "model",
    "model_name",
    "base_url",
)


def _provider_identity(provider: Any) -> tuple[Any, ...]:
    return tuple(getattr(provider, field, None) for field in _PROVIDER_IDENTITY_FIELDS)


def resolve_provider_index(providers: Optional[List[Any]], provider: Any) -> Optional[int]:
    if not providers:
        return None

    for idx, candidate in enumerate(providers):
        if candidate is provider:
            return idx

    provider_identity = _provider_identity(provider)
    matches = [
        idx
        for idx, candidate in enumerate(providers)
        if _provider_identity(candidate) == provider_identity
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def provider_log_label(providers: Optional[List[Any]], provider: Any) -> str:
    provider_index = resolve_provider_index(providers, provider)
    model = getattr(provider, "model", None) or "<unknown-model>"
    provider_name = getattr(provider, "name", None) or "<unknown-provider>"
    index_text = str(provider_index) if provider_index is not None else "unknown"
    parts = [
        f"provider_index={index_text}",
        f"provider_name={provider_name}",
        f"model={model}",
    ]
    return ", ".join(parts)


def build_provider_event(
    provider: Any,
    providers: Optional[List[Any]],
    status: str,
    *,
    error: Optional[BaseException] = None,
    note: Optional[str] = None,
) -> Dict[str, Any]:
    event = {
        "provider_name": getattr(provider, "name", None),
        "model": getattr(provider, "model", None),
        "model_name": getattr(provider, "model_name", None),
        "provider_index": resolve_provider_index(providers, provider),
        "status": status,
    }
    if error is not None:
        event["error_type"] = type(error).__name__
        event["error"] = str(error)
    if note:
        event["note"] = note
    return event


def finalize_provider_trace(history: List[Dict[str, Any]], *, note: Optional[str] = None) -> Dict[str, Any]:
    selected = next((item for item in reversed(history) if item.get("status") == "success"), None)
    trace = {
        "selected_provider_name": selected.get("provider_name") if selected else None,
        "selected_model": selected.get("model") if selected else None,
        "selected_model_name": selected.get("model_name") if selected else None,
        "provider_index": selected.get("provider_index") if selected else None,
        "provider_history": history,
    }
    if note:
        trace["note"] = note
    return trace


def write_run_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    write_json_atomic(path, manifest)
