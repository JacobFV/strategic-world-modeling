from __future__ import annotations

import dataclasses
import hashlib
import keyword
import re
from dataclasses import field as dc_field
from typing import Any

from pydantic import BaseModel, create_model

from .schemas import EntityClassSpec, WorldSchemaSpec


def _import_canvas():
    try:
        from canvas_engineering import ConnectivityPolicy, Field, compile_program
        return ConnectivityPolicy, Field, compile_program
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("canvas-engineering is required. Run `pnpm setup`.") from exc


def schema_hash(schema: WorldSchemaSpec) -> str:
    return hashlib.sha256(schema.model_dump_json().encode("utf-8")).hexdigest()[:16]


def safe_ident(raw: str) -> str:
    ident = re.sub(r"\W+", "_", raw).strip("_")
    if not ident or ident[0].isdigit() or keyword.iskeyword(ident):
        ident = f"x_{ident}"
    return ident


class SchemaMaterializer:
    """Materializes SQLite JSON ontology into runtime Pydantic classes.

    The JSON schema remains canonical. Pydantic is used to validate and expose
    generated entity classes; dataclass instances with canvas_engineering.Field
    values are generated from the same schema solely for compile_program().
    """

    def __init__(self, schema: WorldSchemaSpec):
        self.schema = schema
        self.pydantic_classes: dict[str, type[BaseModel]] = {}

    def materialize_pydantic(self) -> dict[str, type[BaseModel]]:
        for cls in self.schema.classes:
            self._materialize_pydantic_class(cls)
        return self.pydantic_classes

    def _materialize_pydantic_class(self, cls: EntityClassSpec) -> type[BaseModel]:
        if cls.id in self.pydantic_classes:
            return self.pydantic_classes[cls.id]
        fields: dict[str, tuple[Any, Any]] = {}
        for fs in cls.fields:
            py_type: Any = float
            if fs.kind in {"text", "categorical"}:
                py_type = str
            elif fs.kind in {"distribution", "embedding"}:
                py_type = list[float]
            fields[safe_ident(fs.id)] = (py_type | None, None)
        model = create_model(safe_ident(cls.id).title().replace("_", ""), **fields)
        self.pydantic_classes[cls.id] = model
        return model

    def materialize_canvas_root(self) -> Any:
        _, CanvasField, _ = _import_canvas()
        class_map = {c.id: c for c in self.schema.classes}
        selected_entities = self.schema.entities
        if self.schema.projection.entity_ids:
            want = set(self.schema.projection.entity_ids)
            selected_entities = [e for e in selected_entities if e.id in want]

        entity_fields = []
        for ent in selected_entities:
            cls = class_map.get(ent.class_id)
            if not cls:
                continue
            entity_type = self._canvas_entity_type(cls, CanvasField)
            entity_fields.append(
                (
                    safe_ident(ent.id),
                    entity_type,
                    dc_field(default_factory=entity_type),
                )
            )
        if not entity_fields:
            raise ValueError("Schema projection contains no valid entity instances")
        root_type = dataclasses.make_dataclass("DynamicWorldProjection", entity_fields)
        return root_type()

    def _canvas_entity_type(self, cls: EntityClassSpec, CanvasField: Any) -> type:
        members = []
        for fs in cls.fields:
            members.append(
                (
                    safe_ident(fs.id),
                    Any,
                    CanvasField(
                        fs.shape[0],
                        fs.shape[1],
                        period=fs.period,
                        is_output=fs.is_output,
                        loss_weight=fs.loss_weight,
                        semantic_type=fs.semantic_type or fs.label,
                        family=fs.family,
                        carrier=fs.carrier,
                    ),
                )
            )
        namespace = {
            "__coarse__": CanvasField(
                cls.coarse_shape[0],
                cls.coarse_shape[1],
                semantic_type=f"coarse {cls.label}",
                family="state",
                carrier="diffusive",
            )
        }
        return dataclasses.make_dataclass(safe_ident(cls.id).title().replace("_", ""), members, namespace=namespace)


def compile_world(schema: WorldSchemaSpec) -> dict[str, Any]:
    materializer = SchemaMaterializer(schema)
    materializer.materialize_pydantic()
    root = materializer.materialize_canvas_root()
    ConnectivityPolicy, _, compile_program = _import_canvas()
    bound, program = compile_program(
        root,
        T=schema.projection.time_steps,
        d_model=schema.projection.d_model,
        connectivity=ConnectivityPolicy(intra="dense", array_element="ring", temporal="causal"),
        t_current=0,
    )

    canvas_schema = program.schema.to_dict()
    field_registry = _field_registry(schema, bound)
    hierarchy = _hierarchy(schema, bound)
    topology = _topology(schema, canvas_schema, bound)
    layout = _layout(bound, field_registry)

    return {
        "schema_hash": schema_hash(schema),
        "compiler": "canvas_engineering.compile_program",
        "canvas_schema": canvas_schema,
        "program_schema": program.to_dict(),
        "program_summary": program.summary(),
        "d_model": bound.layout.d_model,
        "time_steps": bound.layout.T,
        "num_positions": bound.layout.num_positions,
        "spatial_shape": list(bound.layout.spatial_shape),
        "layout": layout,
        "field_registry": field_registry,
        "hierarchy": hierarchy,
        "topology": topology,
        "program": {"regions": canvas_schema.get("region_programs", program.to_dict().get("region_programs", {}))},
        "diagnostics": {
            "field_count": len(field_registry),
            "region_count": len(bound.field_names),
            "entity_count": len(schema.entities),
            "interaction_count": len(schema.interactions),
            "warnings": _diagnostics(schema, bound),
        },
    }


def _field_registry(schema: WorldSchemaSpec, bound: Any) -> list[dict[str, Any]]:
    class_map = {c.id: c for c in schema.classes}
    entity_map = {safe_ident(e.id): e for e in schema.entities}
    entries: list[dict[str, Any]] = []
    for path in bound.field_names:
        parts = path.split(".")
        ent = entity_map.get(parts[0])
        if not ent:
            continue
        cls = class_map.get(ent.class_id)
        fs = next((f for f in (cls.fields if cls else []) if safe_ident(f.id) == (parts[-1] if len(parts) > 1 else "")), None)
        bf = bound[path]
        indices = bf.indices()
        spec = bf.spec
        entries.append(
            {
                "path": path,
                "entity_id": ent.id,
                "entity_label": ent.label,
                "class_id": ent.class_id,
                "class_label": cls.label if cls else ent.class_id,
                "field_id": fs.id if fs else path,
                "label": fs.label if fs else ent.label,
                "kind": fs.kind if fs else "coarse",
                "unit": fs.unit if fs else None,
                "period": spec.period,
                "family": fs.family if fs else "state",
                "carrier": spec.carrier,
                "loss_weight": spec.loss_weight,
                "semantic_type": spec.semantic_type,
                "observability": fs.observability if fs else "latent",
                "indices": indices,
                "positions": len(indices),
                "bounds": list(spec.bounds),
            }
        )
    return entries


def _hierarchy(schema: WorldSchemaSpec, bound: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen = set()
    for name in bound.field_names:
        parts = name.split(".")
        parent = None
        acc = []
        for i, part in enumerate(parts):
            acc.append(part)
            node_id = ".".join(acc)
            if node_id in seen:
                parent = node_id
                continue
            seen.add(node_id)
            out.append({"id": node_id, "kind": "entity" if i == 0 else "field", "label": part, "parent": parent})
            parent = node_id
    return out


def _topology(schema: WorldSchemaSpec, canvas_schema: dict[str, Any], bound: Any) -> list[dict[str, Any]]:
    topology = []
    for i, c in enumerate(canvas_schema.get("topology", [])):
        topology.append(
            {
                "id": f"compiled_{i}",
                "source": c["src"],
                "target": c["dst"],
                "operator": c.get("operator", "attend"),
                "kind": "compiled",
                "fn": c.get("fn"),
                "weight": c.get("weight", 1.0),
                "t_src": c.get("t_src"),
                "t_dst": c.get("t_dst"),
            }
        )
    known = set(bound.field_names)
    for ix in schema.interactions:
        src = ".".join(safe_ident(p) for p in ix.source.split("."))
        dst = ".".join(safe_ident(p) for p in ix.target.split("."))
        if src in known and dst in known:
            topology.append(
                {
                    "id": ix.id,
                    "source": src,
                    "target": dst,
                    "operator": ix.operator,
                    "kind": "interaction",
                    "sign": ix.sign,
                    "lag": ix.lag,
                    "confidence": ix.confidence,
                    "label": ix.label,
                }
            )
    return topology


def _layout(bound: Any, field_registry: list[dict[str, Any]]) -> dict[str, Any]:
    spatial = list(bound.layout.spatial_shape)
    width = spatial[-1] if spatial else bound.layout.num_positions
    height = spatial[-2] if len(spatial) > 1 else 1
    regions = []
    by_path = {f["path"]: f for f in field_registry}
    for path in bound.field_names:
        bf = bound[path]
        spec = bf.spec
        bounds = spec.bounds
        regions.append(
            {
                "id": path,
                "path": path,
                "label": by_path.get(path, {}).get("label", path),
                "kind": by_path.get(path, {}).get("kind", "region"),
                "bounds": list(bounds),
                "indices": bf.indices(),
                "positions": len(bf.indices()),
                "x": bounds[-2] if len(bounds) >= 4 else 0,
                "y": bounds[-4] if len(bounds) >= 6 else 0,
                "w": max(1, bounds[-1] - bounds[-2]) if len(bounds) >= 4 else 1,
                "h": max(1, bounds[-3] - bounds[-4]) if len(bounds) >= 6 else 1,
            }
        )
    return {"width": width, "height": height, "spatial_shape": spatial, "regions": regions}


def _diagnostics(schema: WorldSchemaSpec, bound: Any) -> list[str]:
    warnings: list[str] = []
    known = set(bound.field_names)
    for ix in schema.interactions:
        src = ".".join(safe_ident(p) for p in ix.source.split("."))
        dst = ".".join(safe_ident(p) for p in ix.target.split("."))
        if src not in known or dst not in known:
            warnings.append(f"Interaction {ix.id} was not attached because {ix.source}->{ix.target} did not resolve to compiled fields")
    return warnings
