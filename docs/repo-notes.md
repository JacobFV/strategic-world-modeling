# Repo Notes

Created at:

```text
/Users/vibestartup/Codew/strategic-world-modeling
```

Reference repositories:

```text
ref/canvas-engineering
  upstream: https://github.com/JacobFV/canvas-engineering
  cloned HEAD: a238d41

ref/general-unified-world-modeling
  upstream: https://github.com/JacobFV/general-unified-world-modeling
  cloned HEAD: 20bb3bc
```

Important upstream ideas to preserve:

- GUWM: typed civilization-scale schema, dynamic entities, projections,
  temporal frequency classes, heterogeneous masked training, curriculum
  training, and environment extraction from a shared dynamics model.
- canvas-engineering: rectangular canvas ABI, typed fields, explicit topology,
  temporal fill modes, process semantics, carriers, clocks, residuals,
  looped attention, and curriculum/grafting path.
- VibeStartup: RHS tab/sidekick interaction, activity contribution model,
  file/entity-first ontology, scenarios as sparse deltas, simulation kernels,
  and multi-mode world visualization.

Public-site documentation and source read for conceptual grounding:

- `ref/general-unified-world-modeling/README.md`
- `ref/general-unified-world-modeling/docs/index.md`
- `ref/general-unified-world-modeling/docs/architecture.md`
- `ref/general-unified-world-modeling/docs/environments.md`
- `ref/general-unified-world-modeling/src/general_unified_world_model/projection/subset.py`
- `ref/general-unified-world-modeling/src/general_unified_world_model/inference.py`
- `ref/general-unified-world-modeling/src/general_unified_world_model/env.py`
- `ref/general-unified-world-modeling/src/general_unified_world_model/llm/projection_builder.py`
- `ref/general-unified-world-modeling/src/general_unified_world_model/training/diffusion.py`
- `ref/general-unified-world-modeling/src/general_unified_world_model/training/heterogeneous.py`
- `ref/canvas-engineering/README.md`
- `ref/canvas-engineering/docs/concepts/canvas.md`
- `ref/canvas-engineering/docs/concepts/topology.md`
- `ref/canvas-engineering/docs/concepts/program-layer.md`
- `ref/canvas-engineering/canvas_engineering/types.py`

Correct architectural interpretation:

- The durable source artifact is SQLite JSON ontology/projection data, not a
  frontend graph document.
- The dynamic real-world ontology is generated as entity instances, include
  paths, synthesized or specialized JSON/Pydantic schema records, field
  metadata, and topology overrides.
- `compile_schema()` and `compile_program()` are the boundary between ontology
  authoring and latent-model execution.
- The Vite frontend should visualize and edit compiled artifacts, then propose
  reviewed patches back to Python.
