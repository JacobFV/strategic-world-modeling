from __future__ import annotations

from .schemas import (
    EntityClassSpec,
    EntityInstanceSpec,
    FieldSpec,
    InteractionSpec,
    ProjectionSpec,
    WorldSchemaSpec,
)


def blank_schema(model_id: str, name: str) -> WorldSchemaSpec:
    return WorldSchemaSpec(
        id=f"schema_{model_id}",
        name=name,
        description="Editable JSON ontology. Add classes, fields, entities, and interactions through chat or Structure.",
        classes=[
            EntityClassSpec(
                id="actor",
                label="Actor",
                description="Generic strategic actor generated as a starting point.",
                fields=[
                    FieldSpec(id="belief", label="Belief State", semantic_type="actor belief latent state", family="state"),
                    FieldSpec(id="incentive", label="Incentive Pressure", semantic_type="actor incentive pressure", family="state"),
                    FieldSpec(id="action", label="Action Intensity", semantic_type="actor action", family="action", carrier="deterministic"),
                ],
            ),
            EntityClassSpec(
                id="environment",
                label="Environment",
                description="Generic system context.",
                fields=[
                    FieldSpec(id="constraint", label="Constraint Pressure", semantic_type="system constraint", family="state"),
                    FieldSpec(id="signal", label="External Signal", semantic_type="external observation signal", family="observation", carrier="deterministic"),
                ],
            ),
        ],
        entities=[
            EntityInstanceSpec(id="actor_a", label="Actor A", class_id="actor"),
            EntityInstanceSpec(id="context", label="Context", class_id="environment"),
        ],
        interactions=[
            InteractionSpec(
                id="actor_context",
                source="context.signal",
                target="actor_a.belief",
                label="context informs actor belief",
                operator="observe",
                sign="positive",
                confidence=0.6,
            ),
            InteractionSpec(
                id="actor_action_context",
                source="actor_a.action",
                target="context.constraint",
                label="actor action changes context",
                operator="intervene",
                sign="unknown",
                confidence=0.4,
            ),
        ],
        projection=ProjectionSpec(include=["*"], entity_ids=["actor_a", "context"], d_model=32, time_steps=12),
    )

