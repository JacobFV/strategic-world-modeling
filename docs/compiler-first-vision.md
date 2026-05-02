# Compiler-First Vision

## Correction

The core product is a SQLite JSON ontology system that materializes runtime
Pydantic/canvas objects and uses `canvas-engineering` as the compiler for
structured latent dynamics.

The frontend should feel like a sophisticated modeling IDE, but the canonical
object being edited is the Python/canvas world:

```text
analyst question
  -> entity and mechanism discovery
  -> JSON schema and dynamic entity projection
  -> compile_program()
  -> BoundSchema + CanvasProgram
  -> evidence-conditioned diffusion / rollout / env extraction
  -> UI visualizations and reviewed patches
```

## What "Causal Ontology" Means Here

The ontology is not only nodes and arrows. It is the full typed structure that
determines what can be represented, learned, conditioned, intervened on, and
visualized:

- JSON/Pydantic hierarchy: domains, subdomains, entity types, nested fields.
- Dynamic entity instances: actual businesses, people, countries, agencies,
  resources, narratives, markets, and events in the current model scope.
- Field metadata: semantic type, period, loss weight, output status, family,
  carrier, tags, unit, observability, and evidence bindings.
- Coarse-grained bridge fields: compressed summaries that route interaction
  across levels without dense all-to-all attention.
- Canvas topology: region-to-region attention operations, temporal offsets,
  fill modes, and connection operators.
- Projection choices: include/exclude paths, dynamic entity set, and fidelity
  levels that decide what exists on the canvas for this question.
- Environment extraction specs: actor observations, action fields, and reward
  functions for CEO, regulator, investor, customer, citizen, or other agents.

The UI causal graph is a view of this ontology, not the source of truth.

## Dynamic Ontology Generation

The system should build the causal ontology while the system is being modeled.

1. Discover entities from user intent, documents, tables, and prior model state.
2. Canonicalize them against an entity registry and existing projections.
3. Select or synthesize Python entity classes when the existing schema is too
   coarse.
4. Instantiate actual entities into a projection, for example
   `entities={"firm_NVDA": Business(), "agency_BIS": Regulator()}`.
5. Choose fidelity per subtree. Important actors get internal structure;
   peripheral actors route through coarse fields.
6. Compile with `compile_schema()` or `compile_program()`.
7. Bind evidence to field paths and run conditional prediction.
8. Use attribution, forecast error, and chat critique to propose schema,
   projection, topology, and evidence patches.

This creates a live loop: modeling work changes the ontology; the ontology
changes the compiled canvas; the compiled canvas changes what can be predicted
and explained; the results reveal where more ontology is needed.

## Role Of The Vite App

The frontend is the workbench for compiled worlds:

- World model registry: model records, versions, checkpoints, training sets,
  eval suites, and selected active model.
- Canvas allocation heatmap: fields, coarse regions, clocks, losses, semantic
  types, observed/missing masks.
- Topology graph: attention/program operators such as observe, integrate, act,
  intervene, predict, and residual.
- Entity ontology view: actual modeled entities and their inherited schema
  substructure.
- Multi-tab world instances: baseline states, rollout branches, interventions,
  comparisons, and eval cases.
- Rollout explorer: baseline and counterfactual trajectories over decoded fields
  with a bottom timeline scrubber.
- Influence gradients: sensitivity to fields, links, topology choices,
  scenarios, evidence, rewards, and projection fidelity.
- Environment view: actor-specific observation/action/reward surfaces extracted
  from the same world model.
- RHS Chat tab: GPT proposes reviewed JSON schema/projection/evidence patches.
- RHS Structure tab: edit include paths, entity set, fidelity, Field metadata,
  topology overrides, interaction dynamics, scenario patches, reward specs, and
  evidence bindings.
- RHS Fine Tune tab: choose sparse examples, train/fine-tune a checkpoint, and
  inspect coverage/calibration.
- RHS Rollouts tab: configure interventions, run sampled futures, cluster top-k
  branches, and open branches as main workspace tabs.

Every durable model edit round-trips through the JSON ontology, runtime
Pydantic/canvas materializer, and canvas-engineering compiler.

## First Completion Target

The first serious milestone should prove the full loop on one domain such as
AI datacenter supply, export controls, or startup market dynamics:

1. A versioned JSON ontology with reusable entity/domain classes.
2. A projection builder that takes a natural-language modeling goal and emits
   include paths plus dynamic entities.
3. A compiler endpoint returning `BoundSchema`, `CanvasProgram`, layout,
   topology, and field registry JSON.
4. Evidence adapters that map claims and time series onto compiled field paths.
5. A conditional rollout backend backed by the trained PyTorch/canvas diffusion
   model API.
6. A Vite frontend that visualizes the compiled ontology and lets the user
   chat/edit/recompile without losing provenance.

This is how the project carries the public-site idea forward: schema authored as
editable JSON/Pydantic ontology, compiled and diffused by canvas-engineering,
with dynamic real-world causal ontologies generated during modeling.
