"""Built-in Strategic World Model presets.

Each preset is a fully-specified WorldSchemaSpec plus sparse training examples
and at least one initial-condition world instance. Presets are seeded on API
startup and exposed via /api/admin/seed-presets for re-seeding.

Presets range simple → sophisticated:
    1. Predator–Prey                 (2 entities, ecological smoke test)
    2. Two-Firm Price Duopoly        (4 entities, microeconomic dynamics)
    3. SEIR Pandemic with Policy     (3 entities, epidemiological with intervention)
    4. Macroeconomic Policy Loop     (6 entities, Phillips/Taylor/expectations)
    5. AI Compute Geopolitics        (8 entities, export-control + capability race)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from .schemas import (
    DynamicsExampleIn,
    EntityClassSpec,
    EntityInstanceSpec,
    FieldSpec,
    InteractionSpec,
    ProjectionSpec,
    SparseFieldFrame,
    SparseFieldValue,
    WorldSchemaSpec,
)


# ---------- builders ----------------------------------------------------------


def fld(
    id: str,
    label: str,
    *,
    semantic: str,
    family: Literal["observation", "state", "memory", "residual", "action"] = "state",
    carrier: Literal["deterministic", "diffusive", "filter", "memory", "residual"] = "diffusive",
    obs: Literal["observed", "estimated", "latent", "assumed"] = "latent",
    kind: Literal["scalar", "probability", "categorical", "distribution", "text", "embedding"] = "scalar",
    weight: float = 1.0,
    period: int = 1,
    is_output: bool = True,
) -> FieldSpec:
    return FieldSpec(
        id=id,
        label=label,
        semantic_type=semantic,
        family=family,
        carrier=carrier,
        observability=obs,
        kind=kind,
        loss_weight=weight,
        period=period,
        is_output=is_output,
    )


def cls(
    id: str,
    label: str,
    *,
    description: str,
    fields: list[FieldSpec],
    coarse: tuple[int, int] = (2, 2),
) -> EntityClassSpec:
    return EntityClassSpec(id=id, label=label, description=description, coarse_shape=coarse, fields=fields)


def ent(
    id: str,
    label: str,
    class_id: str,
    *,
    description: str = "",
    tags: list[str] | None = None,
    fidelity: Literal["coarse", "standard", "deep"] = "standard",
) -> EntityInstanceSpec:
    return EntityInstanceSpec(
        id=id, label=label, class_id=class_id, description=description, tags=tags or [], fidelity=fidelity
    )


def ix(
    id: str,
    src: str,
    dst: str,
    label: str,
    *,
    op: str = "attend",
    sign: Literal["positive", "negative", "nonmonotonic", "unknown"] = "unknown",
    lag: str = "same-period",
    conf: float = 0.5,
) -> InteractionSpec:
    return InteractionSpec(
        id=id, source=src, target=dst, label=label, operator=op, sign=sign, lag=lag, confidence=conf
    )


def frame(t: int, **paths: float) -> SparseFieldFrame:
    return SparseFieldFrame(
        t=t,
        values=[SparseFieldValue(field_path=p, value=v, confidence=1.0) for p, v in paths.items()],
    )


@dataclass
class InitialCondition:
    name: str
    frames: list[SparseFieldFrame]


@dataclass
class Preset:
    name: str
    description: str
    schema: WorldSchemaSpec
    examples: list[DynamicsExampleIn] = field(default_factory=list)
    instances: list[InitialCondition] = field(default_factory=list)


# ---------- 1. Predator–Prey --------------------------------------------------


def predator_prey() -> Preset:
    schema = WorldSchemaSpec(
        id="schema_predator_prey",
        name="Predator–Prey (Simple)",
        description=(
            "Two-species ecological dynamics. Density-dependent reproduction, "
            "predation pressure, and harvest control. Smoke test for any new "
            "compiler or ML change."
        ),
        classes=[
            cls(
                "species",
                "Species",
                description="A population with density, vital rates, and harvest exposure.",
                fields=[
                    fld("density", "Density", semantic="population density per area", carrier="diffusive", obs="estimated"),
                    fld("growth_rate", "Growth Rate", semantic="instantaneous per-capita growth", carrier="filter"),
                    fld("mortality", "Mortality", semantic="per-capita death rate", carrier="filter"),
                    fld("harvest", "Harvest Effort", semantic="exogenous removal pressure", family="action", carrier="deterministic", obs="observed"),
                ],
            ),
        ],
        entities=[
            ent("prey", "Snowshoe Hare", "species", description="Bottom of the modeled chain; logistic growth absent predation."),
            ent("predator", "Canada Lynx", "species", description="Reproduces in proportion to prey density; collapses when prey collapses."),
        ],
        interactions=[
            ix("prey_logistic", "prey.density", "prey.growth_rate", "intrinsic logistic growth", sign="positive", conf=0.85),
            ix("predation_gain", "prey.density", "predator.growth_rate", "prey availability fuels predator reproduction", sign="positive", lag="lag-1", conf=0.8),
            ix("predation_mortality", "predator.density", "prey.mortality", "predator density raises prey mortality", sign="positive", conf=0.85),
            ix("starvation", "prey.density", "predator.mortality", "low prey density raises predator mortality", sign="negative", lag="lag-1", conf=0.7),
            ix("harvest_prey", "prey.harvest", "prey.mortality", "prey harvest adds to mortality", sign="positive", op="intervene", conf=0.95),
            ix("harvest_predator", "predator.harvest", "predator.mortality", "predator harvest adds to mortality", sign="positive", op="intervene", conf=0.95),
        ],
        projection=ProjectionSpec(include=["*"], entity_ids=["prey", "predator"], d_model=32, time_steps=24),
    )
    examples = [
        DynamicsExampleIn(
            title="Classic decade-cycle outbreak",
            context="Prey crest, predator follows with a one-period lag, prey collapse with a two-period lag, predator follows.",
            observed_frames=[
                frame(0, **{"prey.density": 0.70, "predator.density": 0.20}),
                frame(4, **{"prey.density": 0.95, "predator.density": 0.45}),
                frame(8, **{"prey.density": 0.35, "predator.density": 0.70}),
                frame(12, **{"prey.density": 0.18, "predator.density": 0.32}),
                frame(16, **{"prey.density": 0.45, "predator.density": 0.18}),
            ],
        ),
        DynamicsExampleIn(
            title="Sustained harvest collapses both",
            context="Constant prey harvest breaks the cycle and drives predator near-extinction.",
            observed_frames=[
                frame(0, **{"prey.harvest": 0.4, "prey.density": 0.6, "predator.density": 0.3}),
                frame(6, **{"prey.density": 0.25, "predator.density": 0.18}),
                frame(14, **{"prey.density": 0.11, "predator.density": 0.04}),
            ],
        ),
        DynamicsExampleIn(
            title="Predator culling rebounds prey",
            context="Heavy predator harvest collapses predator density; prey rebound logistically.",
            observed_frames=[
                frame(0, **{"predator.harvest": 0.55, "prey.density": 0.4, "predator.density": 0.6}),
                frame(5, **{"prey.density": 0.7, "predator.density": 0.15}),
                frame(12, **{"prey.density": 0.92, "predator.density": 0.08}),
            ],
        ),
    ]
    instances = [
        InitialCondition(
            "Cyclic baseline",
            [frame(0, **{"prey.density": 0.55, "predator.density": 0.18})],
        ),
        InitialCondition(
            "Heavy harvest",
            [frame(0, **{"prey.density": 0.65, "predator.density": 0.22, "prey.harvest": 0.5})],
        ),
    ]
    return Preset(name=schema.name, description=schema.description, schema=schema, examples=examples, instances=instances)


# ---------- 2. Two-Firm Price Duopoly -----------------------------------------


def price_duopoly() -> Preset:
    schema = WorldSchemaSpec(
        id="schema_price_duopoly",
        name="Two-Firm Price Duopoly",
        description=(
            "Two competing firms set price and marketing intensity. Consumers "
            "shift share with switching cost; market demand has elasticity. "
            "Useful for testing intervention/counterfactual UX."
        ),
        classes=[
            cls(
                "firm",
                "Firm",
                description="A producer setting price and marketing; reaping share and margin.",
                fields=[
                    fld("price", "Price", semantic="unit price", family="action", carrier="deterministic", obs="observed"),
                    fld("marketing", "Marketing Spend", semantic="paid acquisition intensity", family="action", carrier="deterministic", obs="observed"),
                    fld("capacity", "Capacity", semantic="production capacity ceiling", family="memory", carrier="memory"),
                    fld("share", "Market Share", semantic="share of category demand", carrier="diffusive", obs="estimated"),
                    fld("margin", "Gross Margin", semantic="contribution margin", carrier="diffusive", obs="estimated"),
                    fld("perceived_quality", "Perceived Quality", semantic="brand-level quality belief", carrier="filter"),
                ],
            ),
            cls(
                "consumer",
                "Consumer",
                description="Aggregate buyers with sentiment, sensitivity, and inertia.",
                fields=[
                    fld("sentiment", "Sentiment", semantic="net brand affinity across firms", carrier="diffusive"),
                    fld("price_sensitivity", "Price Sensitivity", semantic="own-price elasticity sensitivity", carrier="filter"),
                    fld("switching_cost", "Switching Cost", semantic="cost of moving between providers", family="memory", carrier="memory"),
                ],
            ),
            cls(
                "market",
                "Market",
                description="Category-level conditions affecting both firms.",
                fields=[
                    fld("total_demand", "Total Demand", semantic="category demand volume", carrier="diffusive", obs="estimated"),
                    fld("elasticity", "Demand Elasticity", semantic="aggregate price elasticity", carrier="filter"),
                    fld("category_growth", "Category Growth", semantic="secular growth of the category", carrier="filter"),
                    fld("competitive_signal", "Competitive Signal", semantic="leakage of one firm's actions to the other", family="observation", carrier="deterministic", obs="observed"),
                ],
            ),
        ],
        entities=[
            ent("firm_a", "Atlas Co", "firm", description="Premium-tier incumbent."),
            ent("firm_b", "Borealis", "firm", description="Aggressive challenger using price + marketing."),
            ent("consumers", "Consumer Pool", "consumer"),
            ent("market", "Category Market", "market"),
        ],
        interactions=[
            # own-price effects
            ix("price_a_share", "firm_a.price", "firm_a.share", "higher price reduces share", sign="negative", conf=0.85),
            ix("price_b_share", "firm_b.price", "firm_b.share", "higher price reduces share", sign="negative", conf=0.85),
            # cross-price effects
            ix("price_a_share_b", "firm_a.price", "firm_b.share", "A's higher price boosts B's share", sign="positive", conf=0.8),
            ix("price_b_share_a", "firm_b.price", "firm_a.share", "B's higher price boosts A's share", sign="positive", conf=0.8),
            # marketing
            ix("mkt_a_sent", "firm_a.marketing", "consumers.sentiment", "marketing lifts brand sentiment", sign="positive", lag="lag-1", conf=0.7),
            ix("mkt_b_sent", "firm_b.marketing", "consumers.sentiment", "marketing lifts brand sentiment", sign="positive", lag="lag-1", conf=0.7),
            ix("sent_share_a", "consumers.sentiment", "firm_a.share", "sentiment routes share toward A", sign="nonmonotonic", conf=0.55),
            ix("sent_share_b", "consumers.sentiment", "firm_b.share", "sentiment routes share toward B", sign="nonmonotonic", conf=0.55),
            # margin equations
            ix("price_a_margin", "firm_a.price", "firm_a.margin", "higher price lifts unit margin", sign="positive", conf=0.9),
            ix("price_b_margin", "firm_b.price", "firm_b.margin", "higher price lifts unit margin", sign="positive", conf=0.9),
            ix("mkt_a_margin", "firm_a.marketing", "firm_a.margin", "marketing erodes margin near-term", sign="negative", conf=0.75),
            ix("mkt_b_margin", "firm_b.marketing", "firm_b.margin", "marketing erodes margin near-term", sign="negative", conf=0.75),
            # capacity and demand
            ix("cap_a_share", "firm_a.capacity", "firm_a.share", "binding capacity caps share", sign="nonmonotonic", conf=0.6),
            ix("demand_share_a", "market.total_demand", "firm_a.share", "rising demand grows incumbent share", sign="positive", conf=0.45),
            ix("demand_share_b", "market.total_demand", "firm_b.share", "rising demand grows challenger share", sign="positive", conf=0.55),
            ix("growth_demand", "market.category_growth", "market.total_demand", "secular growth lifts demand", sign="positive", conf=0.85),
            ix("elasticity_share_a", "market.elasticity", "firm_a.share", "high elasticity penalizes priciest firm", sign="negative", conf=0.55),
            # quality
            ix("mkt_a_quality", "firm_a.marketing", "firm_a.perceived_quality", "advertising shifts perceived quality", sign="positive", conf=0.5),
            ix("mkt_b_quality", "firm_b.marketing", "firm_b.perceived_quality", "advertising shifts perceived quality", sign="positive", conf=0.5),
            ix("quality_share_a", "firm_a.perceived_quality", "firm_a.share", "perceived quality wins share", sign="positive", conf=0.7),
            ix("quality_share_b", "firm_b.perceived_quality", "firm_b.share", "perceived quality wins share", sign="positive", conf=0.7),
            # switching cost
            ix("switch_share_a", "consumers.switching_cost", "firm_a.share", "switching cost protects incumbent share", sign="positive", conf=0.6),
            # competitive signaling
            ix("price_a_signal", "firm_a.price", "market.competitive_signal", "A's pricing leaks to B", sign="positive", op="observe", conf=0.85),
            ix("signal_price_b", "market.competitive_signal", "firm_b.price", "B reacts to A's price", sign="positive", lag="lag-1", conf=0.7),
        ],
        projection=ProjectionSpec(
            include=["*"], entity_ids=["firm_a", "firm_b", "consumers", "market"], d_model=48, time_steps=20
        ),
    )
    examples = [
        DynamicsExampleIn(
            title="Challenger price war",
            context="Borealis cuts price; Atlas keeps price but raises marketing. Share migrates to B; A's margin holds via mix.",
            observed_frames=[
                frame(0, **{"firm_a.price": 0.70, "firm_b.price": 0.65, "firm_a.share": 0.55, "firm_b.share": 0.35}),
                frame(2, **{"firm_b.price": 0.55, "firm_b.share": 0.42, "firm_a.share": 0.50, "firm_a.marketing": 0.55}),
                frame(6, **{"firm_b.share": 0.50, "firm_a.share": 0.42, "firm_a.margin": 0.32, "firm_b.margin": 0.18}),
                frame(12, **{"firm_b.share": 0.55, "firm_a.share": 0.38, "firm_a.margin": 0.30, "firm_b.margin": 0.16}),
            ],
        ),
        DynamicsExampleIn(
            title="Joint price discipline",
            context="Both firms hold price near 0.7 while category growth rises; total demand and margins both lift.",
            observed_frames=[
                frame(0, **{"firm_a.price": 0.70, "firm_b.price": 0.70, "market.category_growth": 0.04}),
                frame(4, **{"market.total_demand": 0.62, "firm_a.margin": 0.34, "firm_b.margin": 0.32}),
                frame(10, **{"market.total_demand": 0.72, "firm_a.share": 0.52, "firm_b.share": 0.42}),
            ],
        ),
        DynamicsExampleIn(
            title="Elasticity shock from substitute",
            context="External substitute makes consumers price-sensitive; the higher-priced firm loses share faster.",
            observed_frames=[
                frame(0, **{"market.elasticity": 0.4, "firm_a.price": 0.80, "firm_b.price": 0.62, "firm_a.share": 0.55}),
                frame(3, **{"market.elasticity": 0.85, "firm_a.share": 0.45, "firm_b.share": 0.48}),
                frame(9, **{"firm_a.share": 0.34, "firm_b.share": 0.55, "firm_a.margin": 0.22}),
            ],
        ),
    ]
    instances = [
        InitialCondition(
            "Symmetric baseline",
            [frame(0, **{"firm_a.price": 0.70, "firm_b.price": 0.70, "firm_a.share": 0.50, "firm_b.share": 0.45,
                          "market.total_demand": 0.6, "market.elasticity": 0.5, "consumers.sentiment": 0.0})],
        ),
        InitialCondition(
            "Challenger about to cut",
            [frame(0, **{"firm_a.price": 0.75, "firm_b.price": 0.55, "firm_a.share": 0.58, "firm_b.share": 0.36,
                          "firm_b.marketing": 0.6, "market.elasticity": 0.65})],
        ),
    ]
    return Preset(name=schema.name, description=schema.description, schema=schema, examples=examples, instances=instances)


# ---------- 3. SEIR Pandemic with Policy --------------------------------------


def seir_pandemic() -> Preset:
    schema = WorldSchemaSpec(
        id="schema_seir_pandemic",
        name="SEIR Pandemic with Policy",
        description=(
            "Compartmental epidemiology with explicit policy and health-system "
            "feedback. Mobility, masking, and vaccination modulate transmission; "
            "hospital strain drives endogenous policy escalation."
        ),
        classes=[
            cls(
                "cohort",
                "Cohort",
                description="Population cohort tracked through SEIRH compartments and cumulative deaths.",
                fields=[
                    fld("susceptible", "Susceptible", semantic="fraction susceptible", carrier="diffusive", obs="estimated"),
                    fld("exposed", "Exposed", semantic="fraction in latent period", carrier="diffusive", obs="estimated"),
                    fld("infectious", "Infectious", semantic="fraction infectious", carrier="diffusive", obs="estimated"),
                    fld("recovered", "Recovered", semantic="fraction recovered with immunity", carrier="diffusive", obs="estimated"),
                    fld("hospitalized", "Hospitalized", semantic="fraction currently hospitalized", carrier="diffusive", obs="observed"),
                    fld("deaths", "Cumulative Deaths", semantic="cumulative deaths per capita", family="memory", carrier="memory", obs="observed"),
                    fld("contact_rate", "Effective Contact Rate", semantic="contacts × per-contact transmission", carrier="filter"),
                ],
            ),
            cls(
                "policy",
                "Policy Stance",
                description="Government interventions modulating transmission and protection.",
                fields=[
                    fld("mobility_restriction", "Mobility Restriction", semantic="stringency of movement restriction", family="action", carrier="deterministic", obs="observed"),
                    fld("masking", "Masking", semantic="population mask compliance", family="action", carrier="deterministic", obs="observed"),
                    fld("vaccination_rate", "Vaccination Rate", semantic="daily fraction newly vaccinated", family="action", carrier="deterministic", obs="observed"),
                    fld("public_compliance", "Public Compliance", semantic="behavioral compliance with policy", carrier="filter"),
                    fld("policy_fatigue", "Policy Fatigue", semantic="accumulated public resistance", family="memory", carrier="memory"),
                ],
            ),
            cls(
                "health_system",
                "Health System",
                description="Hospital capacity and staff strain.",
                fields=[
                    fld("bed_capacity", "Bed Capacity", semantic="total ICU + ward beds per capita", family="memory", carrier="memory"),
                    fld("strain", "Strain", semantic="utilization above 80%", carrier="diffusive"),
                    fld("staff_burnout", "Staff Burnout", semantic="cumulative burnout pressure", family="memory", carrier="memory"),
                ],
            ),
        ],
        entities=[
            ent("population", "Population", "cohort", description="Single aggregate cohort."),
            ent("policy", "Government Policy", "policy"),
            ent("hospitals", "Hospital System", "health_system"),
        ],
        interactions=[
            # SEIR core
            ix("contact_to_exposed", "population.contact_rate", "population.exposed", "contact rate moves S→E", sign="positive", conf=0.95),
            ix("infectious_to_contact", "population.infectious", "population.contact_rate", "infectious prevalence drives effective contact rate", sign="positive", conf=0.85),
            ix("susceptible_to_exposed", "population.susceptible", "population.exposed", "depletion of S slows new exposures", sign="positive", conf=0.85),
            ix("exposed_to_infectious", "population.exposed", "population.infectious", "incubation transition", sign="positive", lag="lag-1", conf=0.9),
            ix("infectious_to_recovered", "population.infectious", "population.recovered", "recovery rate", sign="positive", lag="lag-1", conf=0.9),
            ix("infectious_to_hospitalized", "population.infectious", "population.hospitalized", "fraction of infectious requiring hospitalization", sign="positive", lag="lag-1", conf=0.7),
            ix("hospitalized_to_deaths", "population.hospitalized", "population.deaths", "hospitalized mortality stream", sign="positive", lag="lag-1", conf=0.65),
            # Policy → contact
            ix("mobility_contact", "policy.mobility_restriction", "population.contact_rate", "mobility restriction lowers contacts", sign="negative", conf=0.85),
            ix("masking_contact", "policy.masking", "population.contact_rate", "masking lowers per-contact transmission", sign="negative", conf=0.7),
            ix("compliance_contact", "policy.public_compliance", "population.contact_rate", "compliance amplifies policy effects", sign="negative", conf=0.6),
            # Vaccination
            ix("vacc_susceptible", "policy.vaccination_rate", "population.susceptible", "vaccination depletes susceptible pool", sign="negative", conf=0.85),
            ix("vacc_recovered", "policy.vaccination_rate", "population.recovered", "vaccination grows immune pool", sign="positive", conf=0.85),
            # Hospital feedback
            ix("hosp_strain", "population.hospitalized", "hospitals.strain", "hospitalization volume feeds strain", sign="positive", conf=0.9),
            ix("capacity_strain", "hospitals.bed_capacity", "hospitals.strain", "capacity reduces strain", sign="negative", conf=0.85),
            ix("strain_mobility", "hospitals.strain", "policy.mobility_restriction", "strain triggers policy escalation", sign="positive", lag="lag-1", conf=0.7),
            ix("strain_burnout", "hospitals.strain", "hospitals.staff_burnout", "strain accumulates as burnout", sign="positive", conf=0.85),
            ix("burnout_capacity", "hospitals.staff_burnout", "hospitals.bed_capacity", "burnout shrinks effective capacity", sign="negative", conf=0.55),
            # Behavioral feedback
            ix("mobility_fatigue", "policy.mobility_restriction", "policy.policy_fatigue", "sustained restriction accumulates fatigue", sign="positive", conf=0.7),
            ix("fatigue_compliance", "policy.policy_fatigue", "policy.public_compliance", "fatigue lowers compliance", sign="negative", conf=0.7),
        ],
        projection=ProjectionSpec(
            include=["*"], entity_ids=["population", "policy", "hospitals"], d_model=48, time_steps=32
        ),
    )
    examples = [
        DynamicsExampleIn(
            title="Unmitigated wave",
            context="Mobility unrestricted, no masking, low initial vaccination. Wave peaks around week 12, hospital strain spikes.",
            observed_frames=[
                frame(0, **{"population.susceptible": 0.95, "population.infectious": 0.005, "policy.masking": 0.1, "policy.mobility_restriction": 0.0}),
                frame(6, **{"population.infectious": 0.04, "population.hospitalized": 0.008, "hospitals.strain": 0.2}),
                frame(12, **{"population.infectious": 0.09, "population.hospitalized": 0.022, "hospitals.strain": 0.85}),
                frame(20, **{"population.infectious": 0.03, "population.recovered": 0.4, "hospitals.strain": 0.5}),
                frame(28, **{"population.infectious": 0.005, "population.recovered": 0.55, "population.deaths": 0.015}),
            ],
        ),
        DynamicsExampleIn(
            title="Early intervention flattens",
            context="Mobility cut to 0.6 and masking ramped at week 2; peak halved and shifted later.",
            observed_frames=[
                frame(0, **{"population.susceptible": 0.95, "population.infectious": 0.005}),
                frame(2, **{"policy.mobility_restriction": 0.6, "policy.masking": 0.7}),
                frame(10, **{"population.infectious": 0.03, "hospitals.strain": 0.45}),
                frame(18, **{"population.infectious": 0.045, "hospitals.strain": 0.6, "policy.policy_fatigue": 0.5}),
                frame(28, **{"population.recovered": 0.45, "population.deaths": 0.006, "policy.public_compliance": 0.55}),
            ],
        ),
        DynamicsExampleIn(
            title="Vaccination race",
            context="Vaccination ramps to 1% per day from week 4; epidemic burns out before reaching capacity ceiling.",
            observed_frames=[
                frame(0, **{"population.susceptible": 0.92, "population.infectious": 0.01}),
                frame(4, **{"policy.vaccination_rate": 0.01}),
                frame(10, **{"population.recovered": 0.25, "population.infectious": 0.03}),
                frame(18, **{"population.recovered": 0.55, "population.infectious": 0.015, "hospitals.strain": 0.4}),
                frame(28, **{"population.recovered": 0.74, "population.deaths": 0.004}),
            ],
        ),
    ]
    instances = [
        InitialCondition(
            "Wave starts",
            [frame(0, **{"population.susceptible": 0.95, "population.exposed": 0.005, "population.infectious": 0.002,
                          "population.recovered": 0.04, "hospitals.bed_capacity": 0.04, "policy.public_compliance": 0.5})],
        ),
        InitialCondition(
            "Mid-pandemic with capacity strain",
            [frame(0, **{"population.susceptible": 0.6, "population.infectious": 0.06, "population.hospitalized": 0.018,
                          "hospitals.strain": 0.8, "policy.policy_fatigue": 0.4, "policy.mobility_restriction": 0.5})],
        ),
    ]
    return Preset(name=schema.name, description=schema.description, schema=schema, examples=examples, instances=instances)


# ---------- 4. Macroeconomic Policy Loop --------------------------------------


def macro_policy() -> Preset:
    schema = WorldSchemaSpec(
        id="schema_macro_policy",
        name="Macroeconomic Policy Loop",
        description=(
            "Six-sector closed loop: central bank rule, fiscal stance, household "
            "consumption with inflation expectations, firm investment and pricing, "
            "labor market, and goods market. Phillips/Taylor + adaptive expectations."
        ),
        classes=[
            cls(
                "central_bank", "Central Bank",
                description="Sets policy rate per Taylor-style reaction; credibility shapes pass-through.",
                fields=[
                    fld("policy_rate", "Policy Rate", semantic="nominal short rate", family="action", carrier="deterministic", obs="observed"),
                    fld("inflation_target", "Inflation Target", semantic="explicit target", family="memory", carrier="memory", obs="observed"),
                    fld("credibility", "Credibility", semantic="anchoring of long-run expectations", carrier="filter"),
                ],
            ),
            cls(
                "government", "Government",
                description="Fiscal authority running deficits and transfers.",
                fields=[
                    fld("fiscal_deficit", "Fiscal Deficit", semantic="primary deficit / GDP", family="action", carrier="deterministic", obs="observed"),
                    fld("transfers", "Transfers", semantic="household transfers / GDP", family="action", carrier="deterministic", obs="observed"),
                    fld("debt_stock", "Debt Stock", semantic="public debt / GDP", family="memory", carrier="memory", obs="observed"),
                ],
            ),
            cls(
                "household", "Household Sector",
                description="Aggregate consumer with savings rate and inflation expectations.",
                fields=[
                    fld("consumption", "Consumption", semantic="real consumption growth", carrier="diffusive", obs="estimated"),
                    fld("savings_rate", "Savings Rate", semantic="net household saving rate", carrier="diffusive", obs="estimated"),
                    fld("inflation_expectation", "Inflation Expectation", semantic="one-year-ahead inflation expectation", carrier="filter"),
                    fld("real_income", "Real Income", semantic="real disposable income growth", carrier="diffusive", obs="estimated"),
                ],
            ),
            cls(
                "firm", "Firm Sector",
                description="Aggregate producers setting investment, hiring, and markups.",
                fields=[
                    fld("investment", "Investment", semantic="capex / GDP", carrier="diffusive", obs="estimated"),
                    fld("hiring", "Hiring", semantic="net hires / labor force", family="action", carrier="deterministic", obs="observed"),
                    fld("markup", "Markup", semantic="price-cost markup", carrier="filter"),
                    fld("output", "Output", semantic="real value added growth", carrier="diffusive", obs="estimated"),
                ],
            ),
            cls(
                "labor_market", "Labor Market",
                fields=[
                    fld("unemployment", "Unemployment", semantic="unemployment rate", carrier="diffusive", obs="observed"),
                    fld("vacancies", "Vacancies", semantic="vacancy rate", carrier="diffusive", obs="observed"),
                    fld("wage_growth", "Wage Growth", semantic="nominal wage growth", carrier="diffusive", obs="observed"),
                ],
                description="Beveridge-curve dynamics between vacancies, unemployment, and wage growth.",
            ),
            cls(
                "goods_market", "Goods Market",
                fields=[
                    fld("cpi_inflation", "CPI Inflation", semantic="headline CPI inflation rate", carrier="diffusive", obs="observed"),
                    fld("output_gap", "Output Gap", semantic="output gap vs potential", carrier="filter"),
                    fld("import_pressure", "Import Pressure", semantic="external price pass-through", family="observation", carrier="deterministic", obs="observed"),
                ],
                description="Inflation and output gap reflecting demand vs capacity and import pressure.",
            ),
        ],
        entities=[
            ent("fed", "Central Bank", "central_bank"),
            ent("treasury", "Government", "government"),
            ent("households", "Households", "household"),
            ent("firms", "Firms", "firm"),
            ent("labor", "Labor Market", "labor_market"),
            ent("goods", "Goods Market", "goods_market"),
        ],
        interactions=[
            # Taylor-style rule
            ix("inflation_to_rate", "goods.cpi_inflation", "fed.policy_rate", "central bank raises rate against inflation", sign="positive", lag="lag-1", conf=0.85),
            ix("gap_to_rate", "goods.output_gap", "fed.policy_rate", "central bank tightens against positive output gap", sign="positive", lag="lag-1", conf=0.7),
            ix("credibility_anchor", "fed.credibility", "households.inflation_expectation", "credibility anchors expectations to target", sign="negative", conf=0.7),
            ix("target_anchor", "fed.inflation_target", "households.inflation_expectation", "target anchors expectations", sign="positive", conf=0.4),
            # rate → spending and investment
            ix("rate_investment", "fed.policy_rate", "firms.investment", "higher rates suppress investment", sign="negative", lag="lag-1", conf=0.85),
            ix("rate_consumption", "fed.policy_rate", "households.consumption", "higher rates raise saving / lower consumption", sign="negative", lag="lag-1", conf=0.65),
            ix("rate_savings", "fed.policy_rate", "households.savings_rate", "higher rates lift saving", sign="positive", conf=0.65),
            # fiscal channel
            ix("deficit_demand", "treasury.fiscal_deficit", "goods.output_gap", "fiscal deficit lifts demand", sign="positive", conf=0.7),
            ix("transfers_consumption", "treasury.transfers", "households.consumption", "transfers boost consumption", sign="positive", conf=0.75),
            ix("deficit_debt", "treasury.fiscal_deficit", "treasury.debt_stock", "deficits accumulate as debt", sign="positive", conf=0.95),
            ix("debt_credibility", "treasury.debt_stock", "fed.credibility", "rising debt strains monetary credibility", sign="negative", conf=0.4),
            # firm pricing
            ix("markup_inflation", "firms.markup", "goods.cpi_inflation", "markups feed inflation", sign="positive", conf=0.8),
            ix("import_pass", "goods.import_pressure", "goods.cpi_inflation", "import prices pass through to CPI", sign="positive", conf=0.8),
            ix("expect_inflation", "households.inflation_expectation", "goods.cpi_inflation", "expectations self-fulfill via wage and pricing", sign="positive", conf=0.65),
            ix("wage_inflation", "labor.wage_growth", "goods.cpi_inflation", "wages pass through into prices", sign="positive", conf=0.7),
            # labor market
            ix("output_hiring", "firms.output", "firms.hiring", "stronger output drives hiring", sign="positive", conf=0.85),
            ix("hiring_unemployment", "firms.hiring", "labor.unemployment", "more hires lower unemployment", sign="negative", conf=0.9),
            ix("hiring_vacancies", "firms.hiring", "labor.vacancies", "demand for workers raises vacancies", sign="positive", conf=0.7),
            ix("phillips", "labor.unemployment", "labor.wage_growth", "Phillips curve: lower u, higher wage growth", sign="negative", conf=0.7),
            ix("vacancies_wages", "labor.vacancies", "labor.wage_growth", "tight labor market lifts wages", sign="positive", conf=0.7),
            # output and consumption feedbacks
            ix("consumption_output", "households.consumption", "firms.output", "consumption demand fuels output", sign="positive", conf=0.85),
            ix("investment_output", "firms.investment", "firms.output", "capex becomes output capacity", sign="positive", lag="lag-1", conf=0.8),
            ix("output_gap_growth", "firms.output", "goods.output_gap", "output growth moves the gap", sign="positive", conf=0.85),
            # income loops
            ix("wage_income", "labor.wage_growth", "households.real_income", "wage growth net of inflation drives real income", sign="positive", conf=0.85),
            ix("inflation_income", "goods.cpi_inflation", "households.real_income", "inflation erodes real income", sign="negative", conf=0.85),
            ix("income_consumption", "households.real_income", "households.consumption", "real income drives consumption", sign="positive", conf=0.85),
        ],
        projection=ProjectionSpec(
            include=["*"],
            entity_ids=["fed", "treasury", "households", "firms", "labor", "goods"],
            d_model=64,
            time_steps=24,
        ),
    )
    examples = [
        DynamicsExampleIn(
            title="Cost-push inflation with hiking cycle",
            context="Import pressure spikes; CPI prints 0.7; credibility holds; Fed raises 4×; inflation rolls over by quarter 6.",
            observed_frames=[
                frame(0, **{"goods.import_pressure": 0.7, "goods.cpi_inflation": 0.04, "fed.policy_rate": 0.005, "fed.credibility": 0.7}),
                frame(2, **{"goods.cpi_inflation": 0.07, "households.inflation_expectation": 0.04, "fed.policy_rate": 0.025}),
                frame(4, **{"fed.policy_rate": 0.05, "firms.investment": 0.18, "households.consumption": 0.18, "labor.unemployment": 0.04}),
                frame(8, **{"goods.cpi_inflation": 0.045, "labor.unemployment": 0.046, "fed.policy_rate": 0.05}),
                frame(14, **{"goods.cpi_inflation": 0.025, "fed.policy_rate": 0.04, "labor.unemployment": 0.05}),
            ],
        ),
        DynamicsExampleIn(
            title="Fiscal-driven boom",
            context="Deficit goes to 6%, transfers spike; consumption and output rise; inflation follows with a lag; Fed reacts late.",
            observed_frames=[
                frame(0, **{"treasury.fiscal_deficit": 0.02, "treasury.transfers": 0.12, "goods.cpi_inflation": 0.02}),
                frame(2, **{"treasury.fiscal_deficit": 0.06, "treasury.transfers": 0.18, "households.consumption": 0.32}),
                frame(6, **{"goods.output_gap": 0.04, "labor.unemployment": 0.035, "labor.wage_growth": 0.05}),
                frame(10, **{"goods.cpi_inflation": 0.06, "fed.policy_rate": 0.04, "firms.investment": 0.21}),
                frame(16, **{"treasury.debt_stock": 1.10, "goods.cpi_inflation": 0.045}),
            ],
        ),
        DynamicsExampleIn(
            title="Credibility shock unanchors expectations",
            context="Credibility drops to 0.3; expectations rise even with no change in headline inflation; wage growth follows.",
            observed_frames=[
                frame(0, **{"fed.credibility": 0.7, "households.inflation_expectation": 0.022}),
                frame(2, **{"fed.credibility": 0.3}),
                frame(5, **{"households.inflation_expectation": 0.05, "labor.wage_growth": 0.045}),
                frame(10, **{"goods.cpi_inflation": 0.06, "fed.policy_rate": 0.055}),
            ],
        ),
    ]
    instances = [
        InitialCondition(
            "Steady state",
            [frame(0, **{"goods.cpi_inflation": 0.02, "fed.policy_rate": 0.025, "fed.credibility": 0.8,
                          "labor.unemployment": 0.045, "labor.wage_growth": 0.03,
                          "households.consumption": 0.2, "firms.investment": 0.18,
                          "treasury.fiscal_deficit": 0.025, "treasury.debt_stock": 1.0})],
        ),
        InitialCondition(
            "Stagflation start",
            [frame(0, **{"goods.cpi_inflation": 0.06, "fed.policy_rate": 0.035, "fed.credibility": 0.55,
                          "labor.unemployment": 0.05, "goods.import_pressure": 0.6,
                          "households.inflation_expectation": 0.045})],
        ),
    ]
    return Preset(name=schema.name, description=schema.description, schema=schema, examples=examples, instances=instances)


# ---------- 5. AI Compute Geopolitics -----------------------------------------


def ai_geopolitics() -> Preset:
    schema = WorldSchemaSpec(
        id="schema_ai_geopolitics",
        name="AI Compute Geopolitics",
        description=(
            "State actors, hyperscaler firms, regulators, and a public discourse "
            "node. Captures export-control policy, capability accumulation, "
            "alignment-stress regulation, and narrative-driven feedback. The most "
            "sophisticated preset: 8 entities, ~30 typed interactions."
        ),
        classes=[
            cls(
                "state",
                "Sovereign State",
                description="A state with industrial policy, export policy, and tolerance for alignment risk.",
                fields=[
                    fld("export_policy", "Export Policy Stringency", semantic="severity of compute / chip export controls", family="action", carrier="deterministic", obs="observed"),
                    fld("industrial_subsidy", "Industrial Subsidy", semantic="domestic compute and fab subsidies / GDP", family="action", carrier="deterministic", obs="observed"),
                    fld("compute_stockpile", "Compute Stockpile", semantic="domestic and accessible advanced compute", family="memory", carrier="memory"),
                    fld("alignment_tolerance", "Alignment Risk Tolerance", semantic="political appetite for alignment-stress externalities", carrier="filter"),
                    fld("strategic_pressure", "Strategic Pressure", semantic="rival-state pressure perceived by leadership", carrier="diffusive"),
                ],
            ),
            cls(
                "hyperscaler",
                "Hyperscaler",
                description="A frontier compute / model provider.",
                fields=[
                    fld("capability", "Capability", semantic="frontier model capability index", carrier="diffusive", obs="estimated"),
                    fld("demand_pipeline", "Demand Pipeline", semantic="contracted enterprise + consumer demand", carrier="diffusive", obs="estimated"),
                    fld("gross_margin", "Gross Margin", semantic="gross margin on AI workloads", carrier="diffusive", obs="estimated"),
                    fld("supply_chain_health", "Supply Chain Health", semantic="HBM, fab, and energy supply health", carrier="filter"),
                    fld("alignment_stress", "Alignment Stress", semantic="open misuse / safety incidents per quarter", carrier="diffusive", obs="observed"),
                    fld("capex", "Capex", semantic="datacenter and chip capex run-rate", family="action", carrier="deterministic", obs="observed"),
                ],
            ),
            cls(
                "regulator",
                "Regulator",
                description="A national / supranational AI regulator.",
                fields=[
                    fld("rule_intensity", "Rule Intensity", semantic="binding rule + enforcement intensity", family="action", carrier="deterministic", obs="observed"),
                    fld("audit_capacity", "Audit Capacity", semantic="staffing and methodological capacity for audit", family="memory", carrier="memory"),
                    fld("compliance_burden", "Compliance Burden", semantic="aggregate compliance cost on firms", carrier="filter"),
                ],
            ),
            cls(
                "narrative",
                "Public Narrative",
                description="Capability perception and anxiety in public discourse.",
                fields=[
                    fld("capability_perception", "Capability Perception", semantic="public + elite perception of frontier capability", family="observation", carrier="deterministic", obs="observed"),
                    fld("public_anxiety", "Public Anxiety", semantic="aggregate AI-related public anxiety", carrier="diffusive"),
                    fld("policy_pressure", "Policy Pressure", semantic="signal pushing regulators to act", carrier="filter"),
                    fld("incident_salience", "Incident Salience", semantic="weight given to recent incidents", family="memory", carrier="memory"),
                ],
            ),
        ],
        entities=[
            ent("us", "United States", "state", description="Sets export controls; sponsors domestic capex via subsidy."),
            ent("cn", "China", "state", description="Builds domestic stockpile under export pressure; subsidizes heavily."),
            ent("eu", "European Union", "state", description="Capacity-constrained; regulator-leaning."),
            ent("meridian", "Meridian Labs", "hyperscaler", description="US frontier hyperscaler."),
            ent("tianhe", "Tianhe Cloud", "hyperscaler", description="China-domestic hyperscaler with constrained advanced supply."),
            ent("regulator_us", "US Frontier Office", "regulator", description="US AI safety regulator."),
            ent("regulator_eu", "EU AI Office", "regulator", description="EU AI regulator (rules-first stance)."),
            ent("discourse", "Public Discourse", "narrative"),
        ],
        interactions=[
            # Export-control flow
            ix("us_policy_cn_stock", "us.export_policy", "cn.compute_stockpile", "US export policy depresses China advanced-compute access", sign="negative", lag="lag-1", conf=0.85),
            ix("us_policy_pressure_cn", "us.export_policy", "cn.strategic_pressure", "US controls raise China strategic pressure", sign="positive", conf=0.85),
            ix("cn_pressure_subsidy", "cn.strategic_pressure", "cn.industrial_subsidy", "pressure escalates Chinese subsidy", sign="positive", lag="lag-1", conf=0.8),
            ix("cn_subsidy_stock", "cn.industrial_subsidy", "cn.compute_stockpile", "domestic subsidy partially offsets controls", sign="positive", lag="lag-1", conf=0.6),
            # US capability path
            ix("us_subsidy_meridian_capex", "us.industrial_subsidy", "meridian.capex", "US subsidy underwrites hyperscaler capex", sign="positive", conf=0.7),
            ix("meridian_capex_capability", "meridian.capex", "meridian.capability", "capex translates into capability with lag", sign="positive", lag="lag-1", conf=0.8),
            ix("us_subsidy_meridian_supply", "us.industrial_subsidy", "meridian.supply_chain_health", "subsidies improve supply chain robustness", sign="positive", conf=0.5),
            # CN capability path
            ix("tianhe_capex_capability", "tianhe.capex", "tianhe.capability", "Tianhe capex translates into capability", sign="positive", lag="lag-1", conf=0.7),
            ix("cn_stock_tianhe", "cn.compute_stockpile", "tianhe.supply_chain_health", "domestic stockpile feeds Tianhe", sign="positive", conf=0.7),
            ix("cn_subsidy_tianhe_capex", "cn.industrial_subsidy", "tianhe.capex", "Chinese subsidy lifts Tianhe capex", sign="positive", conf=0.85),
            # Demand and margin
            ix("meridian_capability_demand", "meridian.capability", "meridian.demand_pipeline", "capability advantage attracts demand", sign="positive", conf=0.85),
            ix("tianhe_capability_demand", "tianhe.capability", "tianhe.demand_pipeline", "capability advantage attracts demand", sign="positive", conf=0.7),
            ix("meridian_supply_margin", "meridian.supply_chain_health", "meridian.gross_margin", "supply slack lifts margin", sign="positive", conf=0.7),
            ix("tianhe_supply_margin", "tianhe.supply_chain_health", "tianhe.gross_margin", "supply slack lifts margin", sign="positive", conf=0.7),
            ix("meridian_demand_margin", "meridian.demand_pipeline", "meridian.gross_margin", "saturated demand lifts margin", sign="positive", conf=0.6),
            # Capability → narrative → regulation
            ix("capability_perception", "meridian.capability", "discourse.capability_perception", "frontier capability shifts perception", sign="positive", conf=0.85),
            ix("perception_anxiety", "discourse.capability_perception", "discourse.public_anxiety", "rising perception raises anxiety", sign="positive", conf=0.7),
            ix("alignment_anxiety", "meridian.alignment_stress", "discourse.public_anxiety", "incidents raise public anxiety", sign="positive", conf=0.85),
            ix("anxiety_policy", "discourse.public_anxiety", "discourse.policy_pressure", "anxiety routes into policy pressure", sign="positive", conf=0.8),
            ix("policy_pressure_us", "discourse.policy_pressure", "regulator_us.rule_intensity", "pressure escalates US regulator", sign="positive", lag="lag-1", conf=0.7),
            ix("policy_pressure_eu", "discourse.policy_pressure", "regulator_eu.rule_intensity", "pressure escalates EU regulator", sign="positive", lag="lag-1", conf=0.75),
            ix("incident_salience_pressure", "discourse.incident_salience", "discourse.policy_pressure", "salience accumulates as pressure", sign="positive", conf=0.6),
            # Regulator → firm
            ix("regulator_us_burden", "regulator_us.rule_intensity", "regulator_us.compliance_burden", "rules become firm-side burden", sign="positive", conf=0.9),
            ix("regulator_eu_burden", "regulator_eu.rule_intensity", "regulator_eu.compliance_burden", "rules become firm-side burden", sign="positive", conf=0.9),
            ix("burden_us_margin", "regulator_us.compliance_burden", "meridian.gross_margin", "compliance burden compresses margin", sign="negative", conf=0.6),
            ix("burden_us_alignment", "regulator_us.compliance_burden", "meridian.alignment_stress", "stricter rules reduce stress", sign="negative", lag="lag-1", conf=0.55),
            # Capability and stress link
            ix("meridian_capability_stress", "meridian.capability", "meridian.alignment_stress", "more powerful systems generate more incidents", sign="positive", conf=0.55),
            ix("incident_salience_pickup", "meridian.alignment_stress", "discourse.incident_salience", "incidents raise salience", sign="positive", conf=0.85),
            # Strategic feedback
            ix("cn_capability_us_pressure", "tianhe.capability", "us.strategic_pressure", "PRC capability raises US pressure", sign="positive", conf=0.7),
            ix("us_pressure_export", "us.strategic_pressure", "us.export_policy", "pressure escalates US export controls", sign="positive", lag="lag-1", conf=0.65),
            ix("us_pressure_subsidy", "us.strategic_pressure", "us.industrial_subsidy", "pressure escalates US subsidy", sign="positive", lag="lag-1", conf=0.6),
            # EU role
            ix("eu_regulator_meridian", "regulator_eu.rule_intensity", "meridian.alignment_stress", "EU rules cap externally observed incidents", sign="negative", conf=0.5),
            ix("eu_regulator_tianhe", "regulator_eu.rule_intensity", "tianhe.gross_margin", "EU compliance erodes Tianhe EU margin", sign="negative", conf=0.4),
        ],
        projection=ProjectionSpec(
            include=["*"],
            entity_ids=["us", "cn", "eu", "meridian", "tianhe", "regulator_us", "regulator_eu", "discourse"],
            d_model=80,
            time_steps=24,
        ),
    )
    examples = [
        DynamicsExampleIn(
            title="2022-style export-control shock",
            context="US tightens export policy from 0.3 to 0.85 in two periods. China stockpile falls a year out; subsidy ramps; Tianhe capex still rises but capability gap widens.",
            observed_frames=[
                frame(0, **{"us.export_policy": 0.30, "cn.compute_stockpile": 0.55, "cn.industrial_subsidy": 0.20,
                            "meridian.capability": 0.55, "tianhe.capability": 0.42}),
                frame(2, **{"us.export_policy": 0.85, "cn.strategic_pressure": 0.7}),
                frame(6, **{"cn.compute_stockpile": 0.42, "cn.industrial_subsidy": 0.45, "tianhe.capex": 0.7}),
                frame(12, **{"meridian.capability": 0.74, "tianhe.capability": 0.50, "us.strategic_pressure": 0.55}),
                frame(20, **{"meridian.capability": 0.85, "tianhe.capability": 0.58, "discourse.capability_perception": 0.7}),
            ],
        ),
        DynamicsExampleIn(
            title="Frontier incident triggers regulation",
            context="A Meridian incident raises alignment_stress. Discourse incident_salience and policy_pressure rise. US regulator escalates by quarter 4. Margin compresses; alignment stress eases by quarter 8.",
            observed_frames=[
                frame(0, **{"meridian.capability": 0.7, "meridian.alignment_stress": 0.15, "regulator_us.rule_intensity": 0.25}),
                frame(2, **{"meridian.alignment_stress": 0.55, "discourse.incident_salience": 0.65, "discourse.policy_pressure": 0.55}),
                frame(4, **{"regulator_us.rule_intensity": 0.65, "regulator_us.compliance_burden": 0.55}),
                frame(6, **{"meridian.gross_margin": 0.42, "meridian.alignment_stress": 0.40}),
                frame(10, **{"regulator_us.audit_capacity": 0.6, "meridian.alignment_stress": 0.22, "meridian.gross_margin": 0.45}),
            ],
        ),
        DynamicsExampleIn(
            title="EU rules compress Tianhe EU margin",
            context="EU regulator escalates rule_intensity; Tianhe EU margin contracts; Meridian benefits indirectly via lower alignment stress.",
            observed_frames=[
                frame(0, **{"regulator_eu.rule_intensity": 0.3, "tianhe.gross_margin": 0.45, "meridian.alignment_stress": 0.4}),
                frame(3, **{"regulator_eu.rule_intensity": 0.7, "regulator_eu.compliance_burden": 0.55}),
                frame(6, **{"tianhe.gross_margin": 0.32, "meridian.alignment_stress": 0.27}),
                frame(12, **{"tianhe.demand_pipeline": 0.42, "meridian.demand_pipeline": 0.65}),
            ],
        ),
    ]
    instances = [
        InitialCondition(
            "Pre-shock baseline",
            [frame(0, **{"us.export_policy": 0.3, "us.industrial_subsidy": 0.25, "us.compute_stockpile": 0.7,
                          "cn.export_policy": 0.2, "cn.industrial_subsidy": 0.4, "cn.compute_stockpile": 0.55,
                          "meridian.capability": 0.55, "meridian.demand_pipeline": 0.6, "meridian.gross_margin": 0.5,
                          "tianhe.capability": 0.42, "tianhe.gross_margin": 0.4,
                          "regulator_us.rule_intensity": 0.25, "regulator_eu.rule_intensity": 0.45,
                          "discourse.capability_perception": 0.5, "discourse.public_anxiety": 0.4})],
        ),
        InitialCondition(
            "Post-incident",
            [frame(0, **{"meridian.capability": 0.7, "meridian.alignment_stress": 0.55,
                          "discourse.incident_salience": 0.7, "discourse.policy_pressure": 0.55,
                          "regulator_us.rule_intensity": 0.4, "tianhe.capability": 0.5})],
        ),
        InitialCondition(
            "Hot export-control regime",
            [frame(0, **{"us.export_policy": 0.85, "cn.strategic_pressure": 0.7, "cn.industrial_subsidy": 0.5,
                          "tianhe.capex": 0.7, "meridian.capability": 0.7, "tianhe.capability": 0.45})],
        ),
    ]
    return Preset(name=schema.name, description=schema.description, schema=schema, examples=examples, instances=instances)


# ---------- registry ----------------------------------------------------------


def all_presets() -> list[Preset]:
    return [
        predator_prey(),
        price_duopoly(),
        seir_pandemic(),
        macro_policy(),
        ai_geopolitics(),
    ]
