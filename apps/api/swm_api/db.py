from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data"
ARTIFACT_DIR = DATA_DIR / "artifacts"
DB_PATH = DATA_DIR / "swm.sqlite3"


def now_ms() -> int:
    return int(time.time() * 1000)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def dumps(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), sort_keys=True)


def loads(value: str | bytes | None, default: Any = None) -> Any:
    if value is None:
        return default
    return json.loads(value)


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS world_models (
              id TEXT PRIMARY KEY,
              name TEXT NOT NULL,
              description TEXT NOT NULL DEFAULT '',
              active_schema_version_id TEXT,
              current_checkpoint_id TEXT,
              compile_status TEXT NOT NULL DEFAULT 'uncompiled',
              tags_json TEXT NOT NULL DEFAULT '[]',
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS schema_versions (
              id TEXT PRIMARY KEY,
              world_model_id TEXT NOT NULL REFERENCES world_models(id) ON DELETE CASCADE,
              version INTEGER NOT NULL,
              schema_json TEXT NOT NULL,
              created_at INTEGER NOT NULL,
              UNIQUE(world_model_id, version)
            );
            CREATE TABLE IF NOT EXISTS compiled_artifacts (
              id TEXT PRIMARY KEY,
              world_model_id TEXT NOT NULL REFERENCES world_models(id) ON DELETE CASCADE,
              schema_version_id TEXT NOT NULL REFERENCES schema_versions(id) ON DELETE CASCADE,
              artifact_json TEXT NOT NULL,
              created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS examples (
              id TEXT PRIMARY KEY,
              world_model_id TEXT NOT NULL REFERENCES world_models(id) ON DELETE CASCADE,
              payload_json TEXT NOT NULL,
              created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS world_instances (
              id TEXT PRIMARY KEY,
              world_model_id TEXT NOT NULL REFERENCES world_models(id) ON DELETE CASCADE,
              payload_json TEXT NOT NULL,
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS training_jobs (
              id TEXT PRIMARY KEY,
              world_model_id TEXT NOT NULL REFERENCES world_models(id) ON DELETE CASCADE,
              payload_json TEXT NOT NULL,
              status TEXT NOT NULL,
              events_json TEXT NOT NULL DEFAULT '[]',
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS rollout_runs (
              id TEXT PRIMARY KEY,
              world_model_id TEXT NOT NULL REFERENCES world_models(id) ON DELETE CASCADE,
              payload_json TEXT NOT NULL,
              status TEXT NOT NULL,
              events_json TEXT NOT NULL DEFAULT '[]',
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS agent_patches (
              id TEXT PRIMARY KEY,
              world_model_id TEXT,
              payload_json TEXT NOT NULL,
              status TEXT NOT NULL,
              created_at INTEGER NOT NULL,
              updated_at INTEGER NOT NULL
            );
            """
        )


def insert_json(table: str, payload: dict[str, Any], *, prefix: str) -> dict[str, Any]:
    rid = payload.get("id") or new_id(prefix)
    ts = now_ms()
    row = {"id": rid, **payload}
    with connect() as db:
        if table in {"examples", "compiled_artifacts"}:
            db.execute(
                f"INSERT INTO {table} (id, world_model_id, payload_json, created_at) VALUES (?, ?, ?, ?)",
                (rid, payload["world_model_id"], dumps(row), ts),
            )
        else:
            raise ValueError(f"insert_json unsupported for {table}")
    return row


def row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {k: row[k] for k in row.keys()}

