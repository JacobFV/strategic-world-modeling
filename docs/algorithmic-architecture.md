# Algorithmic Architecture

## North Star

The system should answer questions like:

- Who are the active entities in this market, business, state, or institution?
- What does each actor want, fear, control, observe, and misunderstand?
- Which fields and mechanisms determine the forecast?
- What changes under alternative interventions, regimes, and actor policies?
- Which assumptions, evidence gaps, and projection choices dominate uncertainty?
- What fidelity is worth paying for, and where can the system stay coarse?

The answer should come from a compiled typed world, not from a free-floating UI
graph.

## Center Of Gravity

The canonical artifact is SQLite JSON ontology plus projection:

```text
JSON schema materialized to Pydantic/canvas objects with Field metadata
  -> dynamic entity instances and include paths
  -> compile_schema() or compile_program()
  -> BoundSchema + CanvasProgram + CanvasTopology
  -> evidence-conditioned world model
  -> rollouts, influence, env extraction, and UI views
```

The Vite app is the visual IDE around this loop. It can render graph views and
run lightweight previews, but durable structure belongs to the Python/canvas
ontology.

## Ontology Layers

There are three ontology layers that should stay distinct.

1. Domain schema: reusable classes such as `Business`, `Individual`,
   `Regulator`, `Country`, `Market`, `Narrative`, `Resource`, and
   domain-specific extensions.
2. Instance ontology: actual entities in the modeled world, such as NVIDIA,
   TSMC, U.S. BIS, hyperscalers, HBM capacity, export-control regimes, or a
   startup's target customer segment.
3. Projection ontology: the concrete subset compiled for the current question:
   include paths, dynamic entity set, coarse-grained summaries, fidelity levels,
   topology overrides, evidence bindings, and actor environment specs.

This lets the product model the world at variable detail. Important entities get
deep internal structure; peripheral entities exist as coarse summaries until the
forecast or attribution says they matter.

## Schema Representation

JSON ontology is the schema source; Pydantic/canvas objects are the runtime
materialization language:

```json
{
  "classes": [{
    "id": "regulator",
    "label": "Regulator",
    "coarse_shape": [2, 4],
    "fields": [
      {"id": "policy_tightness", "kind": "scalar", "period": 30, "family": "state", "carrier": "diffusive"},
      {"id": "legal_risk", "kind": "probability", "period": 30, "family": "state", "carrier": "diffusive"}
    ]
  }]
}
```

A causal field is therefore not just a variable name. It carries:

- spatial allocation and coarse-grain behavior
- temporal period and fill semantics
- family: observation, state, memory, residual, or action
- carrier: deterministic, diffusive, filter, memory, or residual
- loss and output participation
- semantic type and tags for transfer/alignment
- evidence and observability metadata in the application layer

## Dynamic Entities

The app should generate and revise entities while modeling:

```python
projection = project(
    World(),
    include=[
        "financial",
        "macro",
        "supply_chain.semiconductors",
        "regime.export_controls",
    ],
    entities={
        "firm_NVDA": Business(),
        "foundry_TSMC": Business(),
        "agency_US_BIS": Regulator(),
        "segment_hyperscalers": CustomerSegment(),
    },
)
```

When existing classes are too coarse, the ontology builder should synthesize
JSON/Pydantic schema patches, review them, and then compile them.
This is the right place for GPT: not silently predicting numbers, but producing
schema/projection/evidence diffs that the user can inspect.

## Compilation Boundary

`compile_schema()` and `compile_program()` are the boundary between modeling and
execution.

Compiler outputs needed by the frontend:

- field registry: field path, entity, type, unit, semantic type, tags
- canvas layout: region bounds, size, clock, loss weight, output mask
- topology: attention edges, temporal offsets, fill modes, function type
- program semantics: family, carrier, clock, learning, compile mode, operator
- hierarchy: parent/coarse/child relationships
- projection metadata: include source, fidelity, evidence coverage

The UI should render these outputs directly. A topology edge shown in the app
should correspond to compiled topology or an explicit proposed override.

## Modeling Loop

The core loop:

1. User states a modeling goal.
2. LLM and retrieval identify candidate entities, mechanisms, evidence, and
   missing fields.
3. Ontology builder emits JSON schema/projection patches.
4. User accepts, edits, or rejects patches.
5. Backend compiles the projection into canvas artifacts.
6. Evidence adapters map documents, tables, and time series to field paths.
7. World model conditions on observed fields and samples rollouts.
8. Attribution identifies sensitive fields, entities, topology choices, and
   evidence gaps.
9. The system proposes a refined projection or schema patch where fidelity is
   most valuable.

This is dynamic causal ontology generation: the model's own uncertainty and
attribution help decide what ontology needs to exist next.

## Rollouts

A rollout is conditional inference over a compiled world:

```text
observed field values + scenario patches + active regimes + actor actions
  -> encode onto canvas
  -> sample or predict future canvas states
  -> decode target fields and attribution metadata
```

Early implementations can use simple deterministic or statistical dynamics
behind the same API. The API should still be shaped like the diffusion world
model:

- `observe(field_path, value, time, evidence_id)`
- `predict(horizon, scenario, n_samples)`
- `intervene(field_path or action_path, value/distribution)`
- `decode(fields)`
- `to_openenv(obs_fields, act_fields, reward_fn)`

## Influence Gradients

Influence gradients should be computed against the compiled world, not only a
manual graph:

- Field sensitivity: perturb observed or latent fields and resample rollouts.
- Evidence sensitivity: remove or downweight evidence and measure forecast
  drift.
- Topology sensitivity: compare alternative connection/operator/fill choices.
- Fidelity sensitivity: compile with finer or coarser subtrees and compare
  forecast value.
- Actor-action sensitivity: intervene on action fields or learned policies.
- Reward sensitivity: alter actor objective terms in extracted environments.

Methods by maturity:

1. Finite differences over fields, evidence, scenario patches, and topology.
2. Path/coarse-level attribution through compiled hierarchy and topology.
3. Score-function or denoising trajectory attribution for diffusion samples.
4. Differentiable adjoints once learned dynamics expose stable gradients.
5. Approximate Shapley over grouped assumptions for user-facing summaries.

## Actor And Incentive Model

Actor models should map directly to GUWM-style environment extraction:

```text
shared compiled world dynamics
  -> actor-specific observation fields
  -> actor-specific action fields
  -> actor-specific reward function
  -> planner, policy, or RL environment
```

Actors are not generic graph nodes. They are entities with:

- observations: what they can see
- actions: what fields they can write or influence
- objectives: reward terms, constraints, risk preferences, institutional
  pressures, and horizons
- beliefs: internal state about the rest of the world
- policies: rules, bounded-rational choice, optimization, learned policy, or
  human-authored scenario action

The same world model can expose many environments: CEO, CFO, regulator,
competitor, investor, customer, employee, voter, or adversary.

## Frontend Architecture

The Vite app should be generated from compiled metadata.

The app state has one selected world model from a model registry, plus many
opened world instances in the main workspace. A model is the trainable compiled
object. An instance is a concrete initial condition, scenario, evidence set,
rollout branch, or counterfactual opened for inspection.

Primary surfaces:

- Model registry: world models, schema/projection versions, checkpoints,
  training sets, eval suites, and selected active model.
- Ontology map: entity instances, inherited classes, field paths, and fidelity.
- Canvas heatmap: layout, clocks, loss masks, observed values, missing fields.
- Topology/program graph: attention edges, operators, families, carriers.
- Main workspace tabs: baseline world instances, rollout branches,
  counterfactuals, compare views, rollout trees, canvas/evidence/eval views.
- Bottom timeline per world-instance tab: scrub decoded state, interactions,
  gradients, branch divergence, and evidence events.
- 3D time-forward Bayesian graph: nodes arranged in a planar time slice with
  trajectories extending along the time-normal axis.
- Rollout timeline: sampled futures, top-k branch clusters, branch diffs, regime
  transitions, ghost trails, and decisive divergence events.
- Influence gradient view: field/entity/evidence/fidelity sensitivities.
- Statistics panels: lagged correlations, conditional correlations, covariance,
  sensitivity rankings, rollout cluster probabilities, and calibration status.
- Environment view: actor observations, actions, rewards, and policy rollouts.
- Evidence view: claims bound to field paths, contradictions, freshness, source
  reliability.
- RHS Chat tab: GPT over schema, compiled metadata, evidence, rollout state,
  and current selection.
- RHS Model tab: registry, model versions, selected checkpoint, fork/clone, and
  compile status.
- RHS Structure tab: edit projection, fidelity, field metadata, topology
  overrides, interaction dynamics, scenarios, reward specs, and evidence
  bindings.
- RHS Examples tab: sparse training examples, coverage, and missing-example
  suggestions.
- RHS Fine Tune tab: data selection, masked loss coverage, jobs, checkpoints,
  validation, and promotion.
- RHS Rollouts tab: interventions, horizon, sample count, top-k clustering, and
  saved rollout branches.
- RHS Inspector tab: selected node, edge, branch, statistic, field, or time
  event.

The RHS should produce reviewed patches. Patch targets include JSON ontology,
projection configs, evidence bindings, scenario records, and topology/reward
overrides.

The 3D graph should distinguish edge layers. Compiled topology, Bayesian
dependency, causal claims, correlations, interaction pulses, and influence
gradients are different objects and should be independently filterable.

## First Working Algorithm

The first version should complete the compiler loop before pursuing scale:

1. Define the JSON ontology editor and schema registry.
2. Add a projection builder that emits include paths and dynamic entities.
3. Add a compiler service that returns `BoundSchema`, `CanvasProgram`, field
   registry, layout, topology, and hierarchy JSON.
4. Add evidence binding for user-provided claims and small time series.
5. Add a rollout backend backed by trained PyTorch/canvas diffusion checkpoints.
6. Build the Vite workbench to visualize compiled artifacts and submit reviewed
   patches through RHS Chat and Structure tabs.
7. Add influence analysis over fields, evidence, topology, and fidelity.

Large-scale diffusion training can scale from the same checkpoint/job API.
