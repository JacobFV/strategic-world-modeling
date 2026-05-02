# Machine Learning Roadmap

## Principle

Machine learning should serve the JSON/Pydantic ontology and canvas compiler. The main
modeling object is a dynamic typed ontology compiled into a structured latent
canvas, not an opaque predictor and not a separate frontend graph.

The durable artifacts are:

- JSON ontology/projection patches
- compiled `BoundSchema` and `CanvasProgram`
- evidence-to-field bindings
- conditional rollout samples
- attribution over fields, entities, evidence, topology, rewards, and fidelity

## Layer 1: Ontology Synthesis

The first ML problem is generating the right causal ontology for the concrete
system under study.

Inputs:

- user modeling goal
- current schema registry
- current projection
- documents, tables, transcripts, filings, notes, and time series
- compiled field registry and topology
- past accepted/rejected patches

Outputs:

- candidate entities and aliases
- candidate class selections or new JSON/Pydantic schema definitions
- include/exclude paths and fidelity choices
- field additions with `Field` metadata
- topology overrides or connection hypotheses
- evidence binding proposals
- environment extraction specs for strategic actors

Methods:

- LLM extraction and structured generation with schema validation
- retrieval over existing schema docs and field registry
- embedding-based entity resolution and class matching
- program repair loops that run Python import/compile checks
- patch ranking from user accept/reject history
- critique prompts for missing actors, constraints, clocks, incentives, and
  evidence

The LLM should propose code and projection diffs. It should not be treated as
numeric evidence unless it cites external evidence that is separately bound.

## Layer 2: Evidence Canonicalization

The world model can only train and condition well if evidence maps cleanly onto
field paths.

Methods:

- document and table extraction into typed claims
- time-series adapter inference: units, frequency, release lag, revisions
- entity resolution and temporal coreference
- contradiction clustering and claim graph construction
- source reliability priors and freshness decay
- weak supervision label models
- calibrated confidence estimation on historical held-out facts

Runtime products:

- `EvidenceClaim`: source, timestamp, entity, field path, value/distribution
- `EvidenceBinding`: compiled field path plus transformation/normalization
- `PresenceMask`: which canvas fields are observed for a sample
- `EvidenceScore`: reliability, freshness, contradiction, and provenance

This is the bridge into GUWM-style heterogeneous masked training.

## Layer 3: Projection And Fidelity Selection

Projection choice is itself a learning and search problem.

The system should learn which parts of the ontology deserve canvas budget:

- Does adding a competitor's internal financial structure improve forecast
  calibration?
- Does a regulator need deep legal/political substructure or only a coarse
  policy-pressure field?
- Which missing entity causes high residual error or high attribution?
- Which field clocks should be daily, weekly, quarterly, or event-driven?

Methods:

- bandit selection over projection refinements
- Bayesian optimization over fidelity budgets
- active learning using forecast uncertainty and evidence gaps
- marginal value of information estimates
- compile-cost-aware search over include paths and dynamic entity sets
- ablations that compare coarse and fine projections

The result should be a recommended projection patch, not an invisible internal
optimization.

## Layer 4: Canvas Diffusion World Model

The central learned dynamics model should follow the reference architecture:

```text
schema/projection
  -> compile_program()
  -> layout + topology + program semantics
  -> encode observed fields to canvas
  -> masked diffusion / flow matching over output regions
  -> decode future fields and uncertainty
```

Core methods:

- field encoders/decoders for scalar, categorical, distributional, text, vector,
  and event fields
- heterogeneous masked loss using presence masks
- multi-frequency noising that respects field periods
- semantic conditioning from field types and tags
- topology-aware attention masks and connection functions
- coarse-grained hierarchy bottlenecks for scalable cross-entity interaction
- diffusion or flow matching for multimodal rollout distributions
- curriculum training from independent domains to coupled systems
- optional foundation backbone grafting once the schema/API is stable

Candidate objective:

```text
L = masked_field_prediction
  + rollout_consistency
  + evidence_reconstruction
  + calibration
  + intervention_consistency
  + entity_alignment
  + topology_regularization
```

The loss must only apply where fields are present or intentionally supervised.
Missing real-world data should not force samples out of training.

## Layer 5: Rollout And Forecast Inference

Inference is conditional sampling over compiled fields:

- observed evidence fields condition the canvas
- scenario patches alter fields, topology, regimes, or actor actions
- diffusion samples produce future trajectories
- decoders expose field distributions
- attribution methods explain what moved the forecast

Methods:

- conditional diffusion sampling with classifier-free or mask conditioning
- ensembles across model checkpoints and projection choices
- conformal calibration for comparable historical cases
- posterior predictive checks on observed fields
- scenario branch comparison with shared noise seeds
- forecast decomposition by entity, evidence, and topology path

Near-term baselines should share the same API:

- state-space models
- Bayesian structural time series
- dynamic Bayesian networks
- temporal graph neural nets
- Monte Carlo simulations over hand-authored mechanisms

These are useful as baselines and diagnostics, but the product architecture
should keep pointing at compiled canvas worlds.

## Layer 6: Actor Policies And Environments

Strategic modeling requires actors that can observe, act, and optimize.

Use GUWM-style environment extraction:

```text
WorldModel.to_openenv(
    obs_fields=[...],
    act_fields=[...],
    reward_fn=...
)
```

Methods:

- rule and threshold policies for transparent first-pass behavior
- bounded-rational choice models
- model-predictive control over sampled world rollouts
- inverse reinforcement learning from historical decisions
- preference learning from accepted user explanations and real actions
- multi-agent RL or self-play in extracted environments
- counterfactual regret minimization for discrete adversarial settings

The important part is that all actor environments share the same compiled world
dynamics. A CEO, regulator, investor, competitor, and customer differ by
observation/action/reward surfaces, not by separate simulators.

## Layer 7: Causal Discovery And Structure Critique

Causal discovery should propose ontology patches, not assert truth.

Methods:

- lagged time-series discovery such as PCMCI
- invariant causal prediction across regimes
- Granger-style signals as weak evidence only
- neural relational inference for latent links
- LLM mechanism proposal constrained by schema and evidence
- active intervention design: what evidence would distinguish two mechanisms?

Patch output:

```python
ProposedConnection(
    src="firm_NVDA.pricing_power",
    dst="firm_AMD.gross_margin_pressure",
    operator="intervene",
    lag="1-2 quarters",
    confidence=0.42,
    evidence_ids=[...],
    warnings=["observational signal only"],
)
```

Discovery output should be visualized as proposals in RHS Structure, with
warnings and evidence requirements.

## Layer 8: Calibration And Trust

Every forecast surface needs calibration metadata:

- reliability diagrams by field and horizon
- Brier score, CRPS, and interval coverage
- calibration split by projection type and entity class
- residual diagnostics by field family/carrier/clock
- evidence coverage and contradiction warnings
- historical analogs with comparable compiled schemas
- model disagreement across checkpoints, projections, and baselines

The UI should show when the compiled world is underdetermined. A beautiful
rollout without evidence coverage is a modeling liability.

## Practical Build Order

1. Schema registry and Python projection compiler endpoint.
2. Vite workbench that renders compiled field registry, layout, topology, and
   hierarchy.
3. RHS Chat and Structure patch loop for JSON ontology, projection, evidence,
   topology, scenario, and reward edits.
4. Evidence binding and masked sample construction.
5. Small conditional rollout backend with the same API as the future diffusion
   world model.
6. Influence analysis over fields, evidence, topology, actors, and fidelity.
7. Heterogeneous masked training on small real datasets.
8. Projection/fidelity active learning.
9. Actor environment extraction and policy experiments.
10. Larger canvas diffusion training and optional backbone grafting.

This sequence keeps the project aligned with the public-site abstractions:
articulate schema as editable JSON/Pydantic ontology, materialize it into
canvas-engineering objects, compile it into a canvas program, condition and
diffuse over the compiled world, and let the frontend make that process editable
and intelligible.
