# Workbench Product Architecture

## Core Product Loop

The user should be able to say what dynamic they want to model, then iteratively
turn that intent into a compiled and trainable world model:

```text
chat articulation
  -> schema, instances, interactions, and examples
  -> compile world model
  -> fine-tune on sparse dynamics examples
  -> run rollouts
  -> inspect tendencies, gradients, correlations, and counterfactual trails
  -> patch schema / instances / interactions / examples
```

Examples do not need to describe the full world state. They can be sparse
partial trajectories, observations, events, interventions, or interaction
snippets. The training system should use presence masks and field-path bindings
so partial examples still update the relevant parts of the compiled world.

## Durable Objects

### World Model Registry

The app has a registry of world models and one currently selected model.

```ts
type WorldModelRecord = {
  id: string
  name: string
  description: string
  schemaPackage: PythonPackageRef
  projectionSpec: ProjectionSpec
  compiledSchemaHash: string
  currentCheckpointId?: string
  versions: WorldModelVersion[]
  trainingSets: TrainingSetRef[]
  evalSuites: EvalSuiteRef[]
  tags: string[]
}
```

A world model record is the trainable object. It owns schema, dynamic entity
instances, interaction dynamics, compiled canvas artifacts, checkpoints, and
training/eval history.

### World Instance

A world instance is an opened stateful case of a selected world model.

```ts
type WorldInstance = {
  id: string
  worldModelId: string
  name: string
  initialCondition: SparseFieldFrame
  scenario?: ScenarioPatch
  evidenceSetId?: string
  rolloutRunId?: string
  branchId?: string
  decodedFrames: TimelineFrame[]
  graphViewState: GraphViewState
}
```

Most main-area tabs host a world instance. Five tabs can therefore show five
possible rollouts of the same initial state, five interventions, or five
different evidence-conditioned snapshots.

### Training Example

Training examples are sparse by design:

```ts
type DynamicsExample = {
  id: string
  worldModelId: string
  title: string
  context: string
  observedFrames: SparseFieldFrame[]
  interactions: InteractionEvent[]
  scenario?: ScenarioPatch
  outcomeClaims?: EvidenceClaim[]
  fieldPresenceMask: Record<FieldPath, TimeRange[]>
  provenance: EvidenceRef[]
}
```

The point is not to require a complete simulation transcript. A useful example
can say, "when export-control pressure rose and hyperscaler demand stayed
strong, this supply-chain path tightened and gross-margin pressure appeared two
quarters later." The compiler and masked loss decide where that sparse evidence
lands.

## App Shell

The app shell has three persistent regions:

1. Model/header strip: selected world model, checkpoint, compile status,
   evidence set, and global run controls.
2. Main workspace: multiple tabs, usually world instances.
3. RHS sidebar: model-building, structure editing, fine-tuning, rollouts, and
   contextual inspection.

## Main Workspace Tabs

Main tabs are not only pages; they are analytical surfaces.

Primary tab types:

- `WorldInstanceTab`: one world instance with 3D time-forward graph and bottom
  timeline scrubber.
- `CompareTab`: overlays two or more instances, branches, or interventions.
- `RolloutTreeTab`: top-k rollout clusters and branch probabilities.
- `CanvasTab`: compiled canvas allocation, masks, clocks, and field coverage.
- `EvidenceTab`: examples, claims, contradictions, and field bindings.
- `EvalTab`: calibration, forecast error, and checkpoint comparisons.

Every tab that shows a world instance should have a bottom timeline. Cursors can
be independent or linked across tabs for side-by-side comparison.

## RHS Sidebar Tabs

Recommended RHS tabs:

- Chat: articulate the dynamic, critique the model, explain the visible state,
  and propose reviewed patches.
- Model: registry browser, selected model, versions, checkpoints, compile
  status, tags, and clone/fork controls.
- Structure: schema, entity instances, interaction dynamics, fidelity, include
  paths, topology overrides, rewards, and scenario templates.
- Examples: sparse dynamics examples, evidence binding, coverage map, and
  missing-example suggestions.
- Fine Tune: dataset selection, masked-loss coverage, hyperparameters, job
  status, checkpoints, and validation results.
- Rollouts: initial condition, interventions, top-k settings, sample count,
  horizon, branch clustering, and saved rollout runs.
- Inspector: contextual details for the selected node, edge, field, branch,
  trail, statistic, or timeline event.

The sidebar should always preserve provenance. Chat can propose a patch, but the
Structure, Examples, Fine Tune, or Rollouts tabs show the exact object that will
change.

## 3D Time-Forward Graph

The main visual metaphor is a Bayesian/causal graph extruded through time:

```text
XY plane: graph layout inside one time slice
Z axis: time moving forward
node trajectory: entity/field state through time
edge ribbon: interaction, influence, correlation, or compiled topology link
ghost trail: counterfactual or alternate rollout path
```

Within a time slice, nodes should be arranged in a planar layout. Time advances
along the normal direction, forming trajectories. Scrubbing the timeline moves a
time slab through the graph; playing the timeline animates pulses and gradients
across edges.

### Layout Strategy

The XY layout should be stable enough that the user can build spatial memory:

1. Compute a base layout from compiled hierarchy and topology.
2. Use entity clusters as macro anchors.
3. Place fields around their entity at the current fidelity level.
4. Preserve XY identity across time.
5. Apply small state-dependent offsets only when they convey meaningful latent
   movement or regime shift.

The system should avoid chaotic force-graph motion. Most movement should be
through time and through visual encoding, not arbitrary XY drift.

### Granularity

The graph needs zoom levels:

- Entity level: businesses, regulators, resources, narratives, states, people.
- Field level: selected internal fields for an entity.
- Canvas level: compiled field regions and coarse bridge nodes.
- Environment level: actor observations, actions, and reward surfaces.

Zooming into an entity should reveal its field subgraph and inherited schema.
Zooming out should collapse it into a coarse representation matching the
compiled hierarchy.

### Edge Types

Do not collapse all edges into one kind:

- Compiled topology edge: what the canvas model can attend to.
- Bayesian dependency edge: posterior statistical dependency.
- Causal/intervention edge: claimed or learned directional mechanism.
- Correlation edge: synchronous or lagged covariance over rollout samples.
- Gradient edge: sensitivity of target fields to source fields/actions.
- Interaction event edge: a specific pulse or episode in a rollout.

The UI must let users filter these edge layers. A correlation is not a causal
claim; a topology connection is not automatically a discovered mechanism.

## Tendencies

"Tendency" should mean the local directional pressure of the world model:

```text
tendency(field, t) = E[field(t + dt) - field(t) | current world state]
```

Render tendencies as:

- small arrows or drift vectors on nodes
- colored halos for positive/negative pressure
- timeline bands showing when pressure starts or fades
- ranked side stats for strongest expected moves

For diffusion models, tendencies can come from decoded short-horizon samples,
denoising-score summaries, or local conditional means. For early baselines,
finite-horizon Monte Carlo estimates are enough.

## Rollouts

A rollout run should generate many sampled futures, then organize them:

```ts
type RolloutRun = {
  id: string
  worldModelId: string
  sourceInstanceId: string
  scenario: ScenarioPatch
  horizon: TimeHorizon
  sampleCount: number
  branches: RolloutBranch[]
  clusters: RolloutCluster[]
  metrics: RolloutMetric[]
}
```

Top-k rollouts should be top-k clusters, not merely top-k raw samples. Cluster
by outcome fields, regime sequence, important entity state, and intervention
response. Each cluster gets:

- probability mass
- representative trajectory
- interval bands
- decisive divergence events
- dominant gradients and evidence gaps
- saved branch instance that can open in a main tab

## Counterfactuals And Ghost Trails

Counterfactuals should be visible as branch geometry:

- baseline trajectory: solid path
- intervention branch: colored path
- alternate samples: translucent ghost trails
- rejected or low-probability branches: faint trails
- branch point: explicit marker at intervention or divergence time
- shared-prefix region: bundled path before divergence
- divergence ribbons: fields/entities that separate the branches

A compare tab should support shared random seeds so a user can see how the same
latent uncertainty evolves under different interventions.

## Gradients Felt Between Entities

Entity-to-entity gradients should aggregate lower-level field sensitivities:

```text
G[A -> B, horizon h, target Y]
  = aggregate over fields/actions a in A, fields b in B:
      d B.b(t+h) / d A.a(t)
      and d target Y(t+h) / d A.a(t) through B
```

Initial methods:

- finite differences over source entity fields/actions
- intervention resampling with matched seeds
- path attribution over compiled topology and hierarchy
- lagged correlation as a weak, separately labeled statistic

Later methods:

- differentiable adjoints through learned dynamics
- diffusion trajectory attribution
- conditional mutual information over rollout ensembles
- learned sparse influence tensors

Visual encodings:

- edge thickness: magnitude
- color: sign or direction of target effect
- pulse speed: lag
- opacity: confidence/evidence support
- uncertainty braid: variance across samples/checkpoints

## Statistics Panels

The user should be able to inspect:

- field distributions over time
- lagged correlations and cross-correlations
- conditional correlations after controlling for selected fields
- covariance/correlation heatmaps for selected entities
- gradient rankings by target outcome
- strongest branch divergence drivers
- top evidence items supporting a relationship
- calibration status for the selected field/horizon
- rollout cluster probabilities and expected outcomes

These stats should be selection-aware: selecting a node, edge, branch, or time
window updates the Inspector tab.

## Fine-Tuning Workflow

The Fine Tune tab should make the data/model contract visible:

1. Select world model and checkpoint base.
2. Select examples, evidence sets, and held-out eval cases.
3. Show coverage over compiled fields and time periods.
4. Show missing-but-important regions identified by attribution.
5. Configure training budget and objective mix.
6. Start job and stream metrics.
7. Compare checkpoint against previous checkpoint and baselines.
8. Promote checkpoint to the selected world model.

Metrics should include masked prediction loss, calibration, rollout consistency,
counterfactual sanity checks, and field-specific errors where ground truth
exists.

## Rollout Workflow

The Rollouts tab should let the user:

1. Pick source world instance and checkpoint.
2. Define interventions and counterfactual assumptions.
3. Choose horizon, sample count, branch-clustering method, and top-k count.
4. Run the rollout.
5. Save cluster representatives as main workspace tabs.
6. Compare baseline/intervention branches.
7. Export the scenario, rollout run, and attribution summary as reproducible
   artifacts.

## Design Implication

The last-mile value is not "the model predicts X." The value is that the user
can see a dynamic system's tendencies, plausible rollouts, gradients, branch
structure, and counterfactual consequences in a single manipulable space, while
being able to inspect and edit the schema, instances, examples, and training
process that produced that space.
