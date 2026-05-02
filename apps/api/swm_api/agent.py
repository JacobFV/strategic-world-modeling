from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

from .db import new_id
from .schemas import WorldSchemaSpec


OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

SYSTEM_PROMPT = """You are the ontology-building agent inside Strategic World Modeling.
Convert the user's modeling intent into concrete edit operations over a dynamic
Pydantic/canvas world schema. Prefer exact entities, fields, interactions,
examples, and next workflow steps. Return only JSON matching the requested shape.

Supported operations:
- add_entity: value must match EntityInstanceSpec.
- add_field: value must match FieldSpec and target must identify a class.
- add_interaction: value must match InteractionSpec.
- add_example: value should include title, context, observed_frames, interactions.
- open_tab: target should be one of rhs.structure, rhs.examples, rhs.fineTune, rhs.rollouts, main.canvas.
- request_clarification: value should name the missing modeling commitments.

Use the existing schema. Do not invent classes unless necessary; if the schema has
an actor class, put new fields/entities there. Make labels concise and analyst-grade.
"""

PATCH_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "status", "operations"],
    "properties": {
        "summary": {"type": "string"},
        "status": {"type": "string", "enum": ["proposed"]},
        "operations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "target", "rationale", "value"],
                "properties": {
                    "op": {
                        "type": "string",
                        "enum": [
                            "add_entity",
                            "add_field",
                            "add_interaction",
                            "add_example",
                            "open_tab",
                            "request_clarification",
                        ],
                    },
                    "target": {"type": "string"},
                    "rationale": {"type": "string"},
                    "value": {"type": "object", "additionalProperties": True},
                },
            },
        },
    },
}


def build_agent_patch(message: str, schema: WorldSchemaSpec | None, context: dict[str, Any] | None = None) -> dict[str, Any]:
    _load_local_env()
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return _openai_patch(api_key, message, schema, context or {})
    return _offline_patch(message, schema)


def _openai_patch(api_key: str, message: str, schema: WorldSchemaSpec | None, context: dict[str, Any]) -> dict[str, Any]:
    model = os.getenv("OPENAI_MODEL", "gpt-5")
    user_payload = {
        "message": message,
        "active_schema": schema.model_dump() if schema else None,
        "context": context,
        "required_behavior": "Return concrete JSON edit operations for the modeling workbench.",
    }
    payload = {
        "model": model,
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "input_text", "text": json.dumps(user_payload)}]},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "world_model_patch",
                "strict": False,
                "schema": PATCH_JSON_SCHEMA,
            }
        },
    }
    try:
        with httpx.Client(timeout=45) as client:
            response = client.post(
                OPENAI_RESPONSES_URL,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json=payload,
            )
        response.raise_for_status()
        data = response.json()
        text = _extract_output_text(data)
        parsed = json.loads(text)
        return _normalize_patch(parsed, schema)
    except Exception as exc:
        fallback = _offline_patch(message, schema)
        fallback["summary"] = f"OpenAI agent call failed; generated a local patch instead. Reason: {exc}"
        fallback["provider_error"] = str(exc)
        return fallback


def _extract_output_text(data: dict[str, Any]) -> str:
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    for item in data.get("output", []):
        if item.get("type") == "message":
            for part in item.get("content", []):
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    return part["text"]
    raise ValueError("OpenAI response did not contain output_text")


def _normalize_patch(parsed: dict[str, Any], schema: WorldSchemaSpec | None) -> dict[str, Any]:
    operations = parsed.get("operations")
    if not isinstance(operations, list):
        operations = []
    normalized = {
        "summary": str(parsed.get("summary") or "Drafted ontology edits."),
        "status": "proposed",
        "operations": [op for op in operations if isinstance(op, dict) and op.get("op")],
        "provider": "openai",
        "model": os.getenv("OPENAI_MODEL", "gpt-5"),
    }
    if not normalized["operations"]:
        normalized["operations"] = _clarification_op(schema)
    return normalized


def _offline_patch(message: str, schema: WorldSchemaSpec | None) -> dict[str, Any]:
    text = message.lower()
    actor_class = _default_class_id(schema)
    ops: list[dict[str, Any]] = []
    entity_label = _extract_after(message, "entity") or _extract_after(message, "actor")
    field_label = _extract_after(message, "field") or _extract_after(message, "metric") or _extract_after(message, "variable")
    if "entity" in text or "actor" in text or "firm" in text or "startup" in text:
        label = entity_label or "Generated Entity"
        ops.append({
            "op": "add_entity",
            "target": "schema.entities",
            "rationale": "The user introduced a concrete actor that should become an entity instance.",
            "value": {
                "id": _slug(label),
                "label": label,
                "class_id": actor_class,
                "description": "Agent-proposed entity instance",
                "tags": ["agent-proposed"],
                "fidelity": "standard",
            },
        })
    if "field" in text or "metric" in text or "variable" in text or "pressure" in text:
        label = field_label or "Generated Field"
        ops.append({
            "op": "add_field",
            "target": f"schema.classes.{actor_class}.fields",
            "rationale": "The user named a latent or observed quantity needed for rollouts.",
            "value": {
                "id": _slug(label),
                "label": label,
                "kind": "scalar",
                "period": 1,
                "family": "state",
                "carrier": "diffusive",
                "loss_weight": 1,
                "is_output": True,
                "semantic_type": label.lower(),
                "observability": "latent",
                "shape": [1, 1],
            },
        })
    if "train" in text or "fine" in text:
        ops.append({"op": "open_tab", "target": "rhs.fineTune", "rationale": "The user is ready to bind examples and train.", "value": {"requires_examples": True}})
    if not ops:
        ops = _clarification_op(schema)
    return {
        "summary": "Drafted concrete ontology edits from the current conversation.",
        "status": "proposed",
        "operations": ops,
        "provider": "local",
    }


def _clarification_op(schema: WorldSchemaSpec | None) -> list[dict[str, Any]]:
    missing = ["target outcome", "important entities", "observable fields", "interaction dynamics", "training examples"]
    if schema and schema.entities:
        missing.remove("important entities")
    return [{
        "op": "request_clarification",
        "target": "schema",
        "rationale": "The world model needs sharper commitments before compiling useful rollouts.",
        "value": {"missing": missing},
    }]


def _default_class_id(schema: WorldSchemaSpec | None) -> str:
    if not schema or not schema.classes:
        return "actor"
    for cls in schema.classes:
        if cls.id == "actor":
            return cls.id
    return schema.classes[0].id


def _extract_after(message: str, marker: str) -> str | None:
    lower = message.lower()
    idx = lower.find(marker)
    if idx < 0:
        return None
    rest = message[idx + len(marker):].strip(" :,-\n\t")
    if not rest:
        return None
    return rest.split(".")[0].split("\n")[0][:48].strip() or None


def _slug(label: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", label.strip().lower()).strip("_")
    return slug or "generated"


def _load_local_env() -> None:
    root = Path(__file__).resolve().parents[3]
    env_path = root / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
