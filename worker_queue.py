"""Durable Checkpoint Task Queue Worker with Idempotency, Exponential Backoff, DLQ & Feishu Alerting."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


@dataclass
class TaskResult:
    task_id: str
    status: str  # "done" | "dlq"
    attempts: int
    completed_stages: list[str]
    last_error: str
    alert_payload: dict[str, Any] | None = None


def build_feishu_alert_card(task_id: str, stage: str, attempts: int, error: str) -> dict[str, Any]:
    """Build standard Feishu Bot interactive alert card payload for dead-lettered jobs."""
    return {
        "msg_type": "interactive",
        "card": {
            "header": {
                "title": {"tag": "plain_text", "content": f"[Worker DLQ Alert] Task {task_id} Failed"},
                "template": "red",
            },
            "elements": [
                {
                    "tag": "markdown",
                    "content": f"**Task ID**: `{task_id}`\n**Failed Stage**: `{stage}`\n**Attempts**: {attempts}\n**Error**: `{error}`",
                }
            ],
        },
    }


class CheckpointWorkerQueue:
    """SQLite-backed durable task queue supporting checkpoint resume, exponential backoff, and DLQ."""

    def __init__(
        self,
        db_path: Path,
        max_retries: int = 3,
        base_backoff_s: float = 0.01,
        alert_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.alert_hook = alert_hook
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS worker_tasks (
                    task_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    completed_stages_json TEXT NOT NULL DEFAULT '[]',
                    last_error TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def enqueue(self, task_id: str, payload: dict[str, Any]) -> bool:
        """Idempotent task submission: returns True if newly inserted, False if already exists."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO worker_tasks (task_id, payload_json, status, attempts, completed_stages_json, updated_at)
                VALUES (?, ?, 'pending', 0, '[]', ?)
                """,
                (task_id, json.dumps(payload, ensure_ascii=False), now),
            )
            conn.commit()
            return cur.rowcount > 0

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM worker_tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["payload"] = json.loads(d.pop("payload_json"))
        d["completed_stages"] = json.loads(d.pop("completed_stages_json"))
        return d

    def run_task(
        self,
        task_id: str,
        stages: list[tuple[str, Callable[[dict[str, Any]], Any]]],
    ) -> TaskResult:
        """Execute multi-stage job with checkpoint persistence, skipping already-completed stages on resume."""
        row = self.get_task(task_id)
        if row is None:
            raise KeyError(f"Task '{task_id}' not found")
        payload = row["payload"]
        completed: list[str] = list(row["completed_stages"])
        attempts = int(row["attempts"])
        last_error = ""
        failed_stage = ""

        while attempts < self.max_retries:
            attempts += 1
            try:
                for stage_name, fn in stages:
                    if stage_name in completed:
                        continue
                    failed_stage = stage_name
                    fn(payload)
                    completed.append(stage_name)
                    self._save_state(task_id, "running", attempts, completed, "")
                self._save_state(task_id, "done", attempts, completed, "")
                return TaskResult(
                    task_id=task_id,
                    status="done",
                    attempts=attempts,
                    completed_stages=completed,
                    last_error="",
                )
            except Exception as exc:
                last_error = str(exc)
                self._save_state(task_id, "retrying", attempts, completed, last_error)
                if attempts < self.max_retries:
                    time.sleep(self.base_backoff_s * (2 ** (attempts - 1)))

        self._save_state(task_id, "dlq", attempts, completed, last_error)
        alert_card = build_feishu_alert_card(task_id, failed_stage, attempts, last_error)
        if self.alert_hook is not None:
            self.alert_hook(alert_card)
        return TaskResult(
            task_id=task_id,
            status="dlq",
            attempts=attempts,
            completed_stages=completed,
            last_error=last_error,
            alert_payload=alert_card,
        )

    def _save_state(
        self,
        task_id: str,
        status: str,
        attempts: int,
        completed: list[str],
        last_error: str,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE worker_tasks
                SET status = ?, attempts = ?, completed_stages_json = ?, last_error = ?, updated_at = ?
                WHERE task_id = ?
                """,
                (status, attempts, json.dumps(completed, ensure_ascii=False), last_error, now, task_id),
            )
            conn.commit()
