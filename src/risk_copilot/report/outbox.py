"""Human-in-the-loop outbox.

The copilot never sends anything. Reports and escalations are written here as drafts with
status `pending_approval`; only a human, through the CLI (`risk-copilot outbox approve <id>`),
moves a draft to `approved`, which "sends" it (writes it to `sent/`). The model has no tool
that can reach this step.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


class Outbox:
    def __init__(self, root: str | Path = "outputs/outbox"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "sent").mkdir(exist_ok=True)

    def _path(self, item_id: str) -> Path:
        return self.root / f"{item_id}.json"

    def draft(self, kind: str, title: str, body: str, meta: dict | None = None) -> str:
        item_id = f"{time.strftime('%Y%m%d')}-{kind}-{uuid.uuid4().hex[:6]}"
        item = {
            "id": item_id,
            "kind": kind,
            "title": title,
            "status": "pending_approval",
            "created_at": time.time(),
            "body": body,
            "meta": meta or {},
        }
        self._path(item_id).write_text(json.dumps(item, indent=2, default=str), encoding="utf-8")
        return item_id

    def get(self, item_id: str) -> dict:
        p = self._path(item_id)
        if not p.exists():
            raise KeyError(f"no outbox item {item_id!r}")
        return json.loads(p.read_text(encoding="utf-8"))

    def list(self, status: str | None = None) -> list[dict]:
        items = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self.root.glob("*.json"))]
        return [i for i in items if status is None or i["status"] == status]

    def decide(self, item_id: str, approve: bool, approver: str, note: str = "") -> dict:
        item = self.get(item_id)
        if item["status"] != "pending_approval":
            raise ValueError(f"{item_id} is already {item['status']}")
        item.update(
            status="approved" if approve else "rejected", decided_by=approver, decided_at=time.time(), note=note
        )
        self._path(item_id).write_text(json.dumps(item, indent=2, default=str), encoding="utf-8")
        if approve:
            (self.root / "sent" / f"{item_id}.md").write_text(
                f"# {item['title']}\n\n{item['body']}\n", encoding="utf-8"
            )
        return item
