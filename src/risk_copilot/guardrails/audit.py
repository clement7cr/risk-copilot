"""Tamper-evident audit log.

Every model turn, tool call (arguments and full result), guardrail decision and submitted
answer is appended to a JSON-lines file. Each record carries the SHA-256 hash of the previous
record, so any later edit or deletion breaks the chain and is detected by `verify_chain`.
Model risk and audit teams can replay exactly what the copilot saw and did.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _canonical(obj: dict) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


class AuditLog:
    def __init__(self, path: str | Path | None = None, session: str = ""):
        self.path = Path(path) if path else None
        self.session = session
        self.records: list[dict] = []
        self.last_hash = GENESIS
        self.seq = 0
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self.path.exists() and self.path.stat().st_size > 0:
                *_, last = self.path.read_text(encoding="utf-8").splitlines()
                rec = json.loads(last)
                self.last_hash, self.seq = rec["hash"], rec["seq"]

    def with_session(self, session: str) -> AuditLog:
        self.session = session
        return self

    def record(self, kind: str, **payload: Any) -> dict:
        self.seq += 1
        rec = {
            "seq": self.seq,
            "ts": round(time.time(), 3),
            "session": self.session,
            "kind": kind,
            **payload,
            "prev_hash": self.last_hash,
        }
        rec["hash"] = hashlib.sha256(_canonical(rec).encode()).hexdigest()
        self.last_hash = rec["hash"]
        self.records.append(rec)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical(rec) + "\n")
        return rec


def verify_chain(path: str | Path) -> tuple[bool, int | None]:
    """(True, None) if the file is intact, else (False, seq of the first bad record)."""
    prev = GENESIS
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        h = rec.pop("hash")
        if rec.get("prev_hash") != prev or hashlib.sha256(_canonical(rec).encode()).hexdigest() != h:
            return False, rec.get("seq")
        prev = h
    return True, None
