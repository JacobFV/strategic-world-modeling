# Strategic World Modeling

<p align="center">
  <strong>Attention:</strong> active follow-on work has moved to
  <a href="https://github.com/JacobFV/phys-0">JacobFV/phys-0</a>.
</p>

An interactive workbench for modeling markets, businesses, states, institutions,
and other strategic systems as typed causal worlds.

The product goal is not a generic graph dashboard. It is an analyst-grade IDE
for understanding entities, incentives, causal structure, scenario rollouts,
influence gradients, and forecast uncertainty.

The architectural center is compiler-first:

```text
JSON ontology + dynamic entity projection
  -> canvas-engineering compile_schema / compile_program
  -> BoundSchema + CanvasProgram + topology + region metadata
  -> diffusion world model, evidence adapters, environment extraction
  -> Vite workbench for editing, chat, visualization, and rollout control
```

The Vite app should be a rich control plane and ontology workbench, not the
canonical simulator. Its graphs, rollout views, influence gradients, and RHS
chat/editor tabs should be generated from Python-authored schemas and compiled
canvas metadata.

## Reference Checkouts

Local references live under `ref/`:

- `ref/general-unified-world-modeling`
- `ref/canvas-engineering`

They are intentionally gitignored in this parent repo. Treat them as source
material, not vendored code.

## Core Thesis

Every modeled system should compile into linked artifacts:

1. SQLite-stored JSON ontology schemas for typed fields, clocks, families,
   carriers, losses, semantic types, and coarse hierarchy.
2. Runtime entity projections: actual firms, regulators, people, countries,
   narratives, resources, and markets instantiated into the schema at the
   fidelity required by the question.
3. Runtime materialized Pydantic/canvas objects compiled with
   `canvas_engineering.compile_program()` into layout, topology, operators,
   masks, and program semantics.
4. Evidence bindings and scenario patches that condition, edit, and test the
   compiled world.
5. Forecast, rollout, attribution, and environment views exposed through the
   frontend.

Any diagnostic baseline must serve the schema/canvas workflow rather than become
a separate frontend-owned world-model architecture.

## Initial Docs

- `docs/algorithmic-architecture.md`
- `docs/ml-roadmap.md`
- `docs/workbench-product-architecture.md`
- `docs/compiler-first-vision.md`
- `docs/repo-notes.md`

## Run Locally

```bash
pnpm setup
pnpm dev
```

The API runs on `http://127.0.0.1:8787` and the Vite app runs on
`http://127.0.0.1:5173`.

The app is local-first. SQLite stores world model registries, generated JSON
schemas, examples, instances, training jobs, and rollout runs. Checkpoints and
large outputs live under `data/artifacts/`.

Create a local `.env` from `.env.example` and set `OPENAI_API_KEY` plus
`OPENAI_MODEL=gpt-5` to enable the GPT-backed ontology agent.

## Implemented System

- Dynamic SQLite JSON ontology for entity classes, fields, entity instances,
  interactions, projection, and fidelity.
- Runtime Pydantic materialization plus actual canvas-engineering compiler artifacts:
  field registry, hierarchy, layout, topology, and program metadata.
- FastAPI endpoints for model registry, schema versions, compile, sparse
  examples, world instances, PyTorch training jobs, rollout jobs, and agent
  patch proposals.
- Real PyTorch canvas diffusion trainer with masked sparse examples and
  checkpoint save/load.
- Rollout sampling, top-k branch clustering, tendencies, and entity gradient
  aggregates.
- Vite/React workbench with main tabs, RHS tabs, 3D time-forward graph, ghost
  trails, bottom timeline, Structure GUI, Fine Tune, Rollouts, and Inspector.
