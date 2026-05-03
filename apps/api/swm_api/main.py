from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from .agent import build_agent_patch
from .compiler import compile_world
from .db import ARTIFACT_DIR, connect, dumps, init_db, loads, new_id, now_ms
from .ml import rollout, train_diffusion
from .schemas import (
    AgentChatIn,
    DynamicsExampleIn,
    EntityInstanceSpec,
    FieldSpec,
    InteractionSpec,
    RolloutRunCreate,
    TrainingJobCreate,
    WorldInstanceCreate,
    WorldModelCreate,
    WorldSchemaSpec,
)
from .presets import Preset, all_presets
from .seed import blank_schema


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    ensure_presets()
    yield


app = FastAPI(title="Strategic World Modeling API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_presets() -> dict[str, Any]:
    with connect() as db:
        existing = {row["name"] for row in db.execute("SELECT name FROM world_models").fetchall()}
    seeded: list[str] = []
    for preset in all_presets():
        if preset.name in existing:
            continue
        _seed_preset(preset)
        seeded.append(preset.name)
    return {"seeded": seeded, "skipped": sorted(existing & {p.name for p in all_presets()})}


def _seed_preset(preset: Preset) -> None:
    wm = create_world_model(WorldModelCreate(name=preset.name, description=preset.description, schema_spec=preset.schema))
    model_id = wm["id"]
    try:
        compile_model(model_id)
    except Exception as exc:  # surface as event for visibility, don't crash startup
        with connect() as db:
            db.execute(
                "UPDATE world_models SET compile_status=?, updated_at=? WHERE id=?",
                (f"compile_failed: {exc}", now_ms(), model_id),
            )
    for ex in preset.examples:
        create_example(model_id, ex)
    for inst in preset.instances:
        create_instance(WorldInstanceCreate(world_model_id=model_id, name=inst.name, initial_condition=inst.frames))


@app.post("/api/admin/seed-presets")
def reseed_presets() -> dict[str, Any]:
    return ensure_presets()


@app.get("/api/admin/presets")
def list_preset_catalog() -> list[dict[str, Any]]:
    return [
        {
            "name": p.name,
            "description": p.description,
            "classes": len(p.schema.classes),
            "entities": len(p.schema.entities),
            "interactions": len(p.schema.interactions),
            "examples": len(p.examples),
            "instances": len(p.instances),
        }
        for p in all_presets()
    ]


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True}


@app.get("/api/world-models")
def list_world_models() -> list[dict[str, Any]]:
    with connect() as db:
        rows = db.execute("SELECT * FROM world_models ORDER BY created_at DESC").fetchall()
        return [dict(r) | {"tags": loads(r["tags_json"], [])} for r in rows]


@app.post("/api/world-models")
def create_world_model(body: WorldModelCreate) -> dict[str, Any]:
    model_id = new_id("wm")
    ts = now_ms()
    schema = body.schema_spec or blank_schema(model_id, body.name)
    schema_id = new_id("schema")
    with connect() as db:
        db.execute(
            "INSERT INTO world_models (id,name,description,active_schema_version_id,created_at,updated_at) VALUES (?,?,?,?,?,?)",
            (model_id, body.name, body.description, schema_id, ts, ts),
        )
        db.execute(
            "INSERT INTO schema_versions (id,world_model_id,version,schema_json,created_at) VALUES (?,?,?,?,?)",
            (schema_id, model_id, 1, schema.model_dump_json(), ts),
        )
    return get_world_model(model_id)


@app.get("/api/world-models/{model_id}")
def get_world_model(model_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM world_models WHERE id=?", (model_id,)).fetchone()
        if not row:
            raise HTTPException(404, "world model not found")
        schema = db.execute("SELECT * FROM schema_versions WHERE id=?", (row["active_schema_version_id"],)).fetchone()
        artifact = db.execute(
            "SELECT * FROM compiled_artifacts WHERE world_model_id=? ORDER BY created_at DESC LIMIT 1",
            (model_id,),
        ).fetchone()
        return dict(row) | {
            "tags": loads(row["tags_json"], []),
            "active_schema": loads(schema["schema_json"]) if schema else None,
            "compiled_artifact": loads(artifact["artifact_json"]) if artifact else None,
        }


@app.post("/api/world-models/{model_id}/schema-versions")
def create_schema_version(model_id: str, schema: WorldSchemaSpec) -> dict[str, Any]:
    ts = now_ms()
    schema_id = new_id("schema")
    with connect() as db:
        prev = db.execute("SELECT COALESCE(MAX(version),0) FROM schema_versions WHERE world_model_id=?", (model_id,)).fetchone()[0]
        db.execute(
            "INSERT INTO schema_versions (id,world_model_id,version,schema_json,created_at) VALUES (?,?,?,?,?)",
            (schema_id, model_id, prev + 1, schema.model_dump_json(), ts),
        )
        db.execute(
            "UPDATE world_models SET active_schema_version_id=?, compile_status='dirty', updated_at=? WHERE id=?",
            (schema_id, ts, model_id),
        )
    return {"id": schema_id, "version": prev + 1, "schema": schema.model_dump()}


@app.post("/api/world-models/{model_id}/compile")
def compile_model(model_id: str) -> dict[str, Any]:
    with connect() as db:
        model = db.execute("SELECT * FROM world_models WHERE id=?", (model_id,)).fetchone()
        if not model:
            raise HTTPException(404, "world model not found")
        schema_row = db.execute("SELECT * FROM schema_versions WHERE id=?", (model["active_schema_version_id"],)).fetchone()
        schema = WorldSchemaSpec.model_validate(loads(schema_row["schema_json"]))
        artifact = compile_world(schema)
        artifact_id = new_id("compiled")
        payload = {"id": artifact_id, "world_model_id": model_id, "schema_version_id": schema_row["id"], "artifact": artifact}
        ts = now_ms()
        db.execute(
            "INSERT INTO compiled_artifacts (id,world_model_id,schema_version_id,artifact_json,created_at) VALUES (?,?,?,?,?)",
            (artifact_id, model_id, schema_row["id"], dumps(payload), ts),
        )
        db.execute("UPDATE world_models SET compile_status='compiled', updated_at=? WHERE id=?", (ts, model_id))
    return payload


@app.post("/api/world-models/{model_id}/examples")
def create_example(model_id: str, body: DynamicsExampleIn) -> dict[str, Any]:
    ex_id = new_id("ex")
    payload = {"id": ex_id, "world_model_id": model_id, **body.model_dump()}
    with connect() as db:
        db.execute(
            "INSERT INTO examples (id,world_model_id,payload_json,created_at) VALUES (?,?,?,?)",
            (ex_id, model_id, dumps(payload), now_ms()),
        )
    return payload


@app.get("/api/world-models/{model_id}/examples")
def list_examples(model_id: str) -> list[dict[str, Any]]:
    with connect() as db:
        return [loads(r["payload_json"]) for r in db.execute("SELECT * FROM examples WHERE world_model_id=? ORDER BY created_at DESC", (model_id,))]


@app.post("/api/world-instances")
def create_instance(body: WorldInstanceCreate) -> dict[str, Any]:
    inst_id = new_id("wi")
    body_dump = body.model_dump()
    payload = {"id": inst_id, **body_dump, "decoded_frames": body_dump["initial_condition"], "graph_view_state": {}}
    ts = now_ms()
    with connect() as db:
        db.execute(
            "INSERT INTO world_instances (id,world_model_id,payload_json,created_at,updated_at) VALUES (?,?,?,?,?)",
            (inst_id, body.world_model_id, dumps(payload), ts, ts),
        )
    return payload


@app.get("/api/world-instances")
def list_instances(world_model_id: str | None = None) -> list[dict[str, Any]]:
    with connect() as db:
        if world_model_id:
            rows = db.execute("SELECT * FROM world_instances WHERE world_model_id=? ORDER BY created_at DESC", (world_model_id,))
        else:
            rows = db.execute("SELECT * FROM world_instances ORDER BY created_at DESC")
        return [loads(r["payload_json"]) for r in rows]


@app.post("/api/training-jobs")
def create_training_job(body: TrainingJobCreate) -> dict[str, Any]:
    with connect() as db:
        count = db.execute(
            "SELECT COUNT(*) FROM examples WHERE world_model_id=?",
            (body.world_model_id,),
        ).fetchone()[0]
    if count == 0 and not body.example_ids:
        raise HTTPException(400, "Add at least one sparse dynamics example before fine-tuning")
    job_id = new_id("train")
    payload = {"id": job_id, **body.model_dump(), "result": None}
    ts = now_ms()
    with connect() as db:
        db.execute(
            "INSERT INTO training_jobs (id,world_model_id,payload_json,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
            (job_id, body.world_model_id, dumps(payload), "queued", ts, ts),
        )
    threading.Thread(target=_run_training_job, args=(job_id,), daemon=True).start()
    return get_training_job(job_id)


@app.get("/api/training-jobs/{job_id}")
def get_training_job(job_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
        if not row:
            raise HTTPException(404, "training job not found")
        return loads(row["payload_json"]) | {"status": row["status"], "events": loads(row["events_json"], [])}


@app.get("/api/training-jobs/{job_id}/events")
def stream_training_events(job_id: str):
    return StreamingResponse(_event_stream("training_jobs", job_id), media_type="text/event-stream")


def _run_training_job(job_id: str) -> None:
    def emit(ev: dict[str, Any]) -> None:
        _append_event("training_jobs", job_id, ev)

    try:
        _set_status("training_jobs", job_id, "running")
        with connect() as db:
            row = db.execute("SELECT * FROM training_jobs WHERE id=?", (job_id,)).fetchone()
            payload = loads(row["payload_json"])
            artifact_row = db.execute(
                "SELECT * FROM compiled_artifacts WHERE world_model_id=? ORDER BY created_at DESC LIMIT 1",
                (payload["world_model_id"],),
            ).fetchone()
            if not artifact_row:
                raise RuntimeError("compile the world model before training")
            artifact = loads(artifact_row["artifact_json"])["artifact"]
            if payload["example_ids"]:
                q = ",".join("?" for _ in payload["example_ids"])
                examples = [loads(r["payload_json"]) for r in db.execute(f"SELECT * FROM examples WHERE id IN ({q})", payload["example_ids"])]
            else:
                examples = [loads(r["payload_json"]) for r in db.execute("SELECT * FROM examples WHERE world_model_id=?", (payload["world_model_id"],))]
        result = train_diffusion(
            job_id=job_id,
            artifact=artifact,
            examples=examples,
            epochs=payload["epochs"],
            learning_rate=payload["learning_rate"],
            diffusion_steps=payload["diffusion_steps"],
            device=payload["device"],
            emit=emit,
        )
        payload["result"] = result
        checkpoint_id = new_id("ckpt")
        payload["checkpoint_id"] = checkpoint_id
        _save_payload("training_jobs", job_id, payload, "completed")
        with connect() as db:
            db.execute("UPDATE world_models SET current_checkpoint_id=?, updated_at=? WHERE id=?", (job_id, now_ms(), payload["world_model_id"]))
    except Exception as exc:
        emit({"kind": "error", "message": str(exc)})
        _set_status("training_jobs", job_id, "failed")


@app.post("/api/rollout-runs")
def create_rollout_run(body: RolloutRunCreate) -> dict[str, Any]:
    with connect() as db:
        wm = db.execute("SELECT current_checkpoint_id FROM world_models WHERE id=?", (body.world_model_id,)).fetchone()
    if not body.checkpoint_id and (not wm or not wm["current_checkpoint_id"]):
        raise HTTPException(400, "Fine-tune or select a checkpoint before running rollouts")
    run_id = new_id("rollout")
    payload = {"id": run_id, **body.model_dump(), "result": None}
    ts = now_ms()
    with connect() as db:
        db.execute(
            "INSERT INTO rollout_runs (id,world_model_id,payload_json,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
            (run_id, body.world_model_id, dumps(payload), "queued", ts, ts),
        )
    threading.Thread(target=_run_rollout, args=(run_id,), daemon=True).start()
    return get_rollout_run(run_id)


@app.get("/api/rollout-runs/{run_id}")
def get_rollout_run(run_id: str) -> dict[str, Any]:
    with connect() as db:
        row = db.execute("SELECT * FROM rollout_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            raise HTTPException(404, "rollout not found")
        return loads(row["payload_json"]) | {"status": row["status"], "events": loads(row["events_json"], [])}


@app.get("/api/rollout-runs/{run_id}/events")
def stream_rollout_events(run_id: str):
    return StreamingResponse(_event_stream("rollout_runs", run_id), media_type="text/event-stream")


def _run_rollout(run_id: str) -> None:
    try:
        _set_status("rollout_runs", run_id, "running")
        with connect() as db:
            row = db.execute("SELECT * FROM rollout_runs WHERE id=?", (run_id,)).fetchone()
            payload = loads(row["payload_json"])
            artifact = loads(db.execute(
                "SELECT artifact_json FROM compiled_artifacts WHERE world_model_id=? ORDER BY created_at DESC LIMIT 1",
                (payload["world_model_id"],),
            ).fetchone()[0])["artifact"]
            inst = loads(db.execute("SELECT payload_json FROM world_instances WHERE id=?", (payload["source_instance_id"],)).fetchone()[0])
            checkpoint_job_id = payload.get("checkpoint_id")
            if not checkpoint_job_id:
                wm = db.execute("SELECT current_checkpoint_id FROM world_models WHERE id=?", (payload["world_model_id"],)).fetchone()
                checkpoint_job_id = wm["current_checkpoint_id"] if wm else None
            checkpoint_path = None
            if checkpoint_job_id:
                job = db.execute("SELECT payload_json FROM training_jobs WHERE id=?", (checkpoint_job_id,)).fetchone()
                if job:
                    checkpoint_path = loads(job["payload_json"]).get("result", {}).get("checkpoint_path")
        result = rollout(
            artifact=artifact,
            checkpoint_path=checkpoint_path,
            source_frames=inst.get("initial_condition", []),
            horizon=payload["horizon"],
            sample_count=payload["sample_count"],
            top_k=payload["top_k"],
        )
        payload["result"] = result
        _save_payload("rollout_runs", run_id, payload, "completed")
    except Exception as exc:
        _append_event("rollout_runs", run_id, {"kind": "error", "message": str(exc)})
        _set_status("rollout_runs", run_id, "failed")


@app.post("/api/agent/chat")
def agent_chat(body: AgentChatIn) -> dict[str, Any]:
    patch_id = new_id("patch")
    schema = None
    if body.world_model_id:
        with connect() as db:
            row = db.execute("SELECT active_schema_version_id FROM world_models WHERE id=?", (body.world_model_id,)).fetchone()
            if row:
                schema_row = db.execute("SELECT schema_json FROM schema_versions WHERE id=?", (row["active_schema_version_id"],)).fetchone()
                if schema_row:
                    schema = WorldSchemaSpec.model_validate(loads(schema_row["schema_json"]))
    patch = build_agent_patch(body.message, schema, body.context)
    payload = {
        "id": patch_id,
        "world_model_id": body.world_model_id,
        **patch,
        "status": "proposed",
    }
    with connect() as db:
        db.execute(
            "INSERT INTO agent_patches (id,world_model_id,payload_json,status,created_at,updated_at) VALUES (?,?,?,?,?,?)",
            (patch_id, body.world_model_id, dumps(payload), "proposed", now_ms(), now_ms()),
        )
    return payload


@app.post("/api/agent/patches/{patch_id}/apply")
def apply_agent_patch(patch_id: str) -> dict[str, Any]:
    with connect() as db:
        patch_row = db.execute("SELECT * FROM agent_patches WHERE id=?", (patch_id,)).fetchone()
        if not patch_row:
            raise HTTPException(404, "agent patch not found")
        patch = loads(patch_row["payload_json"])
        model_id = patch.get("world_model_id")
        model = db.execute("SELECT * FROM world_models WHERE id=?", (model_id,)).fetchone()
        if not model:
            raise HTTPException(404, "world model not found")
        schema_row = db.execute("SELECT * FROM schema_versions WHERE id=?", (model["active_schema_version_id"],)).fetchone()
        schema = WorldSchemaSpec.model_validate(loads(schema_row["schema_json"]))

    changed_schema = False
    created_examples: list[dict[str, Any]] = []
    applied = 0
    for op in patch.get("operations", []):
        result = _apply_agent_operation(schema, model_id, op)
        if result["applied"]:
            applied += 1
        changed_schema = changed_schema or result["changed_schema"]
        if result.get("example"):
            created_examples.append(result["example"])

    new_schema_version = None
    ts = now_ms()
    with connect() as db:
        if changed_schema:
            schema_id = new_id("schema")
            prev = db.execute("SELECT COALESCE(MAX(version),0) FROM schema_versions WHERE world_model_id=?", (model_id,)).fetchone()[0]
            db.execute(
                "INSERT INTO schema_versions (id,world_model_id,version,schema_json,created_at) VALUES (?,?,?,?,?)",
                (schema_id, model_id, prev + 1, schema.model_dump_json(), ts),
            )
            db.execute(
                "UPDATE world_models SET active_schema_version_id=?, compile_status='dirty', updated_at=? WHERE id=?",
                (schema_id, ts, model_id),
            )
            new_schema_version = {"id": schema_id, "version": prev + 1}
        db.execute("UPDATE agent_patches SET status='applied', updated_at=? WHERE id=?", (ts, patch_id))
    return {
        "id": patch_id,
        "status": "applied",
        "applied_operations": applied,
        "schema_version": new_schema_version,
        "created_examples": created_examples,
    }


def _apply_agent_operation(schema: WorldSchemaSpec, model_id: str, op: dict[str, Any]) -> dict[str, Any]:
    kind = op.get("op")
    value = op.get("value") if isinstance(op.get("value"), dict) else {}
    if kind == "add_entity":
        entity = EntityInstanceSpec.model_validate(value)
        if not any(existing.id == entity.id for existing in schema.entities):
            schema.entities.append(entity)
        if entity.id not in schema.projection.entity_ids:
            schema.projection.entity_ids.append(entity.id)
        return {"applied": True, "changed_schema": True}
    if kind == "add_field":
        target = str(op.get("target", ""))
        class_id = target.split("schema.classes.", 1)[-1].split(".", 1)[0] if "schema.classes." in target else None
        cls = next((candidate for candidate in schema.classes if candidate.id == class_id), None) or (schema.classes[0] if schema.classes else None)
        if not cls:
            return {"applied": False, "changed_schema": False}
        field = FieldSpec.model_validate(value)
        if not any(existing.id == field.id for existing in cls.fields):
            cls.fields.append(field)
        return {"applied": True, "changed_schema": True}
    if kind == "add_interaction":
        interaction = InteractionSpec.model_validate(value)
        if not any(existing.id == interaction.id for existing in schema.interactions):
            schema.interactions.append(interaction)
        return {"applied": True, "changed_schema": True}
    if kind == "add_example":
        example = DynamicsExampleIn.model_validate(value)
        payload = create_example(model_id, example)
        return {"applied": True, "changed_schema": False, "example": payload}
    return {"applied": False, "changed_schema": False}


def _append_event(table: str, row_id: str, event: dict[str, Any]) -> None:
    with connect() as db:
        row = db.execute(f"SELECT events_json FROM {table} WHERE id=?", (row_id,)).fetchone()
        events = loads(row["events_json"], []) if row else []
        events.append({"t": now_ms(), **event})
        db.execute(f"UPDATE {table} SET events_json=?, updated_at=? WHERE id=?", (dumps(events), now_ms(), row_id))


def _set_status(table: str, row_id: str, status: str) -> None:
    with connect() as db:
        db.execute(f"UPDATE {table} SET status=?, updated_at=? WHERE id=?", (status, now_ms(), row_id))


def _save_payload(table: str, row_id: str, payload: dict[str, Any], status: str) -> None:
    with connect() as db:
        db.execute(f"UPDATE {table} SET payload_json=?, status=?, updated_at=? WHERE id=?", (dumps(payload), status, now_ms(), row_id))


def _event_stream(table: str, row_id: str):
    import time

    sent = 0
    while True:
        with connect() as db:
            row = db.execute(f"SELECT events_json,status FROM {table} WHERE id=?", (row_id,)).fetchone()
        if not row:
            yield "event: error\ndata: not found\n\n"
            return
        events = loads(row["events_json"], [])
        for ev in events[sent:]:
            yield f"data: {json.dumps(ev)}\n\n"
        sent = len(events)
        if row["status"] in {"completed", "failed"}:
            yield f"event: status\ndata: {row['status']}\n\n"
            return
        time.sleep(0.5)
