export type FieldKind = 'scalar' | 'probability' | 'categorical' | 'distribution' | 'text' | 'embedding'
export type RegionFamily = 'observation' | 'state' | 'memory' | 'residual' | 'action'
export type Carrier = 'deterministic' | 'diffusive' | 'filter' | 'memory' | 'residual'

export interface FieldSpec {
  id: string
  label: string
  kind: FieldKind
  unit?: string | null
  period: number
  family: RegionFamily
  carrier: Carrier
  loss_weight: number
  is_output: boolean
  semantic_type: string
  observability: 'observed' | 'estimated' | 'latent' | 'assumed'
  bounds?: [number | null, number | null] | null
  shape: [number, number]
}

export interface EntityClassSpec {
  id: string
  label: string
  description: string
  coarse_shape: [number, number]
  fields: FieldSpec[]
  children: EntityClassSpec[]
}

export interface EntityInstanceSpec {
  id: string
  label: string
  class_id: string
  description: string
  tags: string[]
  fidelity: 'coarse' | 'standard' | 'deep'
}

export interface InteractionSpec {
  id: string
  source: string
  target: string
  label: string
  operator: string
  sign: 'positive' | 'negative' | 'nonmonotonic' | 'unknown'
  lag: string
  confidence: number
  evidence_ids: string[]
}

export interface WorldSchemaSpec {
  id: string
  name: string
  description: string
  classes: EntityClassSpec[]
  entities: EntityInstanceSpec[]
  interactions: InteractionSpec[]
  projection: { include: string[]; exclude: string[]; entity_ids: string[]; d_model: number; time_steps: number }
}

export interface SparseFieldValue {
  field_path: string
  value: number | string | number[]
  confidence: number
  evidence_id?: string | null
}

export interface SparseFieldFrame {
  t: number
  values: SparseFieldValue[]
}

export interface CompiledArtifact {
  id?: string
  artifact?: CompiledArtifact
  schema_hash: string
  compiler?: string
  d_model: number
  time_steps: number
  num_positions: number
  layout: { width: number; height: number; regions: LayoutRegion[] }
  field_registry: FieldRegistryEntry[]
  hierarchy: HierarchyEntry[]
  topology: TopologyEdge[]
  program: { regions: Record<string, Record<string, unknown>> }
  diagnostics: Record<string, unknown>
}

export interface LayoutRegion {
  id: string
  path: string
  label: string
  kind: string
  start: number
  positions: number
  x: number
  y: number
  w: number
  h: number
}

export interface FieldRegistryEntry {
  path: string
  entity_id: string
  entity_label: string
  class_id: string
  class_label: string
  field_id: string
  label: string
  kind: string
  unit?: string | null
  period: number
  family: string
  carrier: string
  loss_weight: number
  semantic_type: string
  observability: string
  start: number
  positions: number
}

export interface HierarchyEntry {
  id: string
  kind: string
  label: string
  class_id?: string
  parent?: string | null
}

export interface TopologyEdge {
  id: string
  source: string
  target: string
  operator: string
  kind: string
  sign?: string
  lag?: string
  confidence?: number
  label?: string
}

export interface WorldModelRecord {
  id: string
  name: string
  description: string
  active_schema_version_id: string
  current_checkpoint_id?: string | null
  compile_status: string
  active_schema?: WorldSchemaSpec
  compiled_artifact?: { artifact: CompiledArtifact } | null
}

export interface WorldInstance {
  id: string
  world_model_id: string
  name: string
  initial_condition: SparseFieldFrame[]
  decoded_frames: SparseFieldFrame[]
  scenario?: unknown
  graph_view_state: Record<string, unknown>
}

export interface DynamicsExample {
  id: string
  world_model_id: string
  title: string
  context: string
  observed_frames: SparseFieldFrame[]
}

export interface Job {
  id: string
  status: 'queued' | 'running' | 'completed' | 'failed'
  events: Array<Record<string, unknown>>
  result?: Record<string, unknown> | null
  checkpoint_id?: string
}

export interface RolloutRun extends Job {
  source_instance_id: string
  result?: {
    frames: SparseFieldFrame[]
    branches: RolloutBranch[]
    tendencies: Array<{ field_path: string; drift: number; uncertainty: number }>
    gradients: Array<{ source: string; target: string; strength: number; sign: string }>
    stats: Record<string, unknown>
  } | null
}

export interface RolloutBranch {
  id: string
  label: string
  probability: number
  representative_frames: SparseFieldFrame[]
  score: number
}

export interface AgentOperation {
  op: 'add_entity' | 'add_field' | 'add_interaction' | 'add_example' | 'open_tab' | 'request_clarification'
  target: string
  rationale?: string
  value: Record<string, unknown>
}

export interface AgentPatch {
  id: string
  world_model_id?: string | null
  summary: string
  status: 'proposed'
  operations: AgentOperation[]
  provider?: string
  model?: string
  provider_error?: string
}
