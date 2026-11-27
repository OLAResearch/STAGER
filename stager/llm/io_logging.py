"""Optional JSONL logging for model API request/response payloads."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _to_jsonable(value: Any) -> Any:
    """Best-effort conversion of SDK objects into JSON-serializable values."""
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _to_jsonable(model_dump(mode="json"))
        except TypeError:
            return _to_jsonable(model_dump())

    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def record_model_io(
    *,
    log_dir: Path | str,
    provider: str,
    model: str,
    api: str,
    request: dict[str, Any],
    response: Any | None,
    latency_ms: float | None,
    error: BaseException | None = None,
) -> None:
    """Append one model API attempt to ``model_io.jsonl``."""
    path = Path(log_dir) / "model_io.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)

    record: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "provider": provider,
        "model": model,
        "api": api,
        "request": _to_jsonable(request),
        "response": _to_jsonable(response),
        "latency_ms": latency_ms,
        "error": None,
    }
    if error is not None:
        record["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
