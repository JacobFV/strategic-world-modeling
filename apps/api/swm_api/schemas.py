from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field, ConfigDict


FieldKind = Literal["scalar", "probability", "categorical", "distribution", "text", "embedding"]
RegionFamily = Literal["observation", "state", "memory", "residual", "action"]
Carrier = Literal["deterministic", "diffusive", "filter", "memory", "residual"]


class FieldSpec(BaseModel):
    id: str
    label: str
    kind: FieldKind = "scalar"
    unit: str | None = None
    period: int = Field(default=1, ge=1)
    family: RegionFamily = "state"
    carrier: Carrier = "diffusive"
    loss_weight: float = Field(default=1.0, ge=0)
    is_output: bool = True
    semantic_type: str = ""
    observability: Literal["observed", "estimated", "latent", "assumed"] = "latent"
    bounds: tuple[float | None, float | None] | None = None
    shape: tuple[int, int] = (1, 1)


class EntityClassSpec(BaseModel):
    id: str
    label: str
    description: str = ""
    coarse_shape: tuple[int, int] = (2, 2)
    fields: list[FieldSpec] = Field(default_factory=list)
    children: list["EntityClassSpec"] = Field(default_factory=list)


class EntityInstanceSpec(BaseModel):
    id: str
    label: str
    class_id: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    fidelity: Literal["coarse", "standard", "deep"] = "standard"


class InteractionSpec(BaseModel):
    id: str
    source: str
    target: str
    label: str = ""
    operator: str = "attend"
    sign: Literal["positive", "negative", "nonmonotonic", "unknown"] = "unknown"
    lag: str = "same-period"
    confidence: float = Field(default=0.5, ge=0, le=1)
    evidence_ids: list[str] = Field(default_factory=list)


class ProjectionSpec(BaseModel):
    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=list)
    entity_ids: list[str] = Field(default_factory=list)
    d_model: int = Field(default=32, ge=4, le=512)
    time_steps: int = Field(default=12, ge=1, le=256)


class WorldSchemaSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str = ""
    classes: list[EntityClassSpec] = Field(default_factory=list)
    entities: list[EntityInstanceSpec] = Field(default_factory=list)
    interactions: list[InteractionSpec] = Field(default_factory=list)
    projection: ProjectionSpec = Field(default_factory=ProjectionSpec)


class SparseFieldValue(BaseModel):
    field_path: str
    value: float | str | list[float]
    confidence: float = Field(default=1.0, ge=0, le=1)
    evidence_id: str | None = None


class SparseFieldFrame(BaseModel):
    t: int = Field(ge=0)
    values: list[SparseFieldValue] = Field(default_factory=list)


class InteractionEvent(BaseModel):
    t: int = Field(ge=0)
    source: str
    target: str
    kind: str = "interaction"
    strength: float = 1.0
    label: str = ""


class ScenarioPatch(BaseModel):
    id: str
    label: str
    operations: list[dict[str, Any]] = Field(default_factory=list)


class DynamicsExampleIn(BaseModel):
    title: str
    context: str = ""
    observed_frames: list[SparseFieldFrame] = Field(default_factory=list)
    interactions: list[InteractionEvent] = Field(default_factory=list)
    scenario: ScenarioPatch | None = None
    provenance: list[str] = Field(default_factory=list)


class WorldModelCreate(BaseModel):
    name: str
    description: str = ""
    schema_spec: WorldSchemaSpec | None = None


class WorldInstanceCreate(BaseModel):
    world_model_id: str
    name: str
    initial_condition: list[SparseFieldFrame] = Field(default_factory=list)
    scenario: ScenarioPatch | None = None


class TrainingJobCreate(BaseModel):
    world_model_id: str
    schema_version_id: str | None = None
    example_ids: list[str] = Field(default_factory=list)
    epochs: int = Field(default=8, ge=1, le=500)
    batch_size: int = Field(default=4, ge=1, le=64)
    learning_rate: float = Field(default=1e-3, gt=0, le=1)
    diffusion_steps: int = Field(default=40, ge=4, le=1000)
    device: str = "auto"


class RolloutRunCreate(BaseModel):
    world_model_id: str
    source_instance_id: str
    checkpoint_id: str | None = None
    scenario: ScenarioPatch | None = None
    horizon: int = Field(default=12, ge=1, le=256)
    sample_count: int = Field(default=24, ge=1, le=256)
    top_k: int = Field(default=5, ge=1, le=20)
    target_fields: list[str] = Field(default_factory=list)


class AgentChatIn(BaseModel):
    world_model_id: str | None = None
    message: str
    context: dict[str, Any] = Field(default_factory=dict)


EntityClassSpec.model_rebuild()
