"""Concurrent, inode-efficient persistence for rollout audit records."""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
from typing import Any, Mapping


AUDIT_JSONL_NAME = "agent_audits.jsonl"


def append_audit(audit_dir: Path, audit: Mapping[str, Any]) -> Path:
    """Append one JSONL record under an inter-process exclusive file lock."""

    audit_dir.mkdir(parents=True, exist_ok=True)
    path = audit_dir / AUDIT_JSONL_NAME
    payload = (
        json.dumps(audit, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o660)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        remaining = memoryview(payload)
        while remaining:
            written = os.write(descriptor, remaining)
            if written == 0:
                raise OSError("zero-byte write while appending rollout audit")
            remaining = remaining[written:]
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
    return path
