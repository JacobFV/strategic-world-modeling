import * as THREE from 'three'
import type { CompiledArtifact, RolloutBranch, RolloutRun, SparseFieldFrame, TopologyEdge } from '../types'

export interface GraphNode {
  id: string
  label: string
  entity: string
  entityLabel: string
  family: string
  carrier: string
  x: number
  y: number
  values: number[]
  observed: boolean[]
}

export interface GraphEdge {
  id: string
  source: GraphNode
  target: GraphNode
  kind: string
  label?: string
  strength: number
  sign: string
}

export interface EntityHaloSpec {
  id: string
  label: string
  cx: number
  cy: number
  r: number
  nodeIds: string[]
}

export interface BranchTrailSpec {
  id: string
  label: string
  probability: number
  color: string
  points: THREE.Vector3[]
  data: RolloutBranch
}

export interface GradientArrowSpec {
  id: string
  from: THREE.Vector3
  to: THREE.Vector3
  color: string
  strength: number
}

export interface BuiltGraph {
  nodes: GraphNode[]
  edges: GraphEdge[]
  entityHalos: EntityHaloSpec[]
  branchTrails: BranchTrailSpec[]
  gradientArrows: GradientArrowSpec[]
  horizon: number
  bounds: number
  stats: { nodes: number; edges: number; branches: number; horizon: number }
}

const BRANCH_PALETTE = ['#d6a85a', '#9aa07a', '#7a9aa0', '#a07a9a', '#a09a7a', '#7aa09a']

export function buildGraph(
  artifact?: CompiledArtifact,
  frames: SparseFieldFrame[] = [],
  rollout?: RolloutRun,
): BuiltGraph {
  const fields = (artifact?.field_registry ?? []).slice(0, 96)
  const entityIds = Array.from(new Set(fields.map((f) => f.entity_id)))
  const entityCount = Math.max(entityIds.length, 1)
  const ringRadius = Math.max(4, entityCount * 0.85)

  const entityCenters = new Map<string, { cx: number; cy: number; label: string }>()
  entityIds.forEach((eid, i) => {
    const angle = (i / entityCount) * Math.PI * 2
    const sample = fields.find((f) => f.entity_id === eid)
    entityCenters.set(eid, {
      cx: Math.cos(angle) * ringRadius,
      cy: Math.sin(angle) * ringRadius,
      label: sample?.entity_label ?? eid,
    })
  })

  const fieldsByEntity = new Map<string, typeof fields>()
  for (const f of fields) {
    const arr = fieldsByEntity.get(f.entity_id) ?? []
    arr.push(f)
    fieldsByEntity.set(f.entity_id, arr)
  }

  const decoded = rollout?.result?.frames ?? frames
  const horizon = Math.max(decoded.length, artifact?.time_steps ?? 12)

  const nodes: GraphNode[] = []
  fieldsByEntity.forEach((entityFields, eid) => {
    const center = entityCenters.get(eid)!
    const k = entityFields.length
    entityFields.forEach((f, i) => {
      const localAngle = (i / Math.max(k, 1)) * Math.PI * 2
      const localR = 1.2 + (i % 3) * 0.18
      const x = center.cx + Math.cos(localAngle) * localR
      const y = center.cy + Math.sin(localAngle) * localR
      const values: number[] = []
      const observed: boolean[] = []
      for (let t = 0; t < horizon; t++) {
        const fr = decoded[t]
        const v = fr?.values.find((x) => x.field_path === f.path)
        values.push(v ? Number(v.value) : 0)
        observed.push(Boolean(v))
      }
      nodes.push({
        id: f.path,
        label: f.label,
        entity: eid,
        entityLabel: f.entity_label,
        family: f.family,
        carrier: f.carrier,
        x,
        y,
        values,
        observed,
      })
    })
  })

  const nodeMap = new Map(nodes.map((n) => [n.id, n]))
  const edges: GraphEdge[] = (artifact?.topology ?? [])
    .map((e: TopologyEdge): GraphEdge | null => {
      const source = nodeMap.get(e.source)
      const target = nodeMap.get(e.target)
      if (!source || !target) return null
      return {
        id: e.id,
        source,
        target,
        kind: e.kind,
        label: e.label,
        strength: e.confidence ?? 0.45,
        sign: e.sign ?? 'unknown',
      }
    })
    .filter((e): e is GraphEdge => e !== null)
    .slice(0, 160)

  const entityHalos: EntityHaloSpec[] = []
  entityCenters.forEach((c, eid) => {
    const owned = nodes.filter((n) => n.entity === eid)
    if (!owned.length) return
    const r = Math.max(...owned.map((n) => Math.hypot(n.x - c.cx, n.y - c.cy))) + 0.6
    entityHalos.push({ id: eid, label: c.label, cx: c.cx, cy: c.cy, r, nodeIds: owned.map((n) => n.id) })
  })

  const branchTrails: BranchTrailSpec[] = (rollout?.result?.branches ?? [])
    .slice(0, 6)
    .flatMap((b, i) => {
      const color = BRANCH_PALETTE[i % BRANCH_PALETTE.length]
      return nodes.slice(0, 18).map((n) => {
        const points = b.representative_frames.map((fr, t) => {
          const v = Number(fr.values.find((x) => x.field_path === n.id)?.value ?? 0)
          return new THREE.Vector3(n.x + v * 0.45, n.y, t)
        })
        return { id: `${b.id}:${n.id}`, label: b.label, probability: b.probability, color, points, data: b }
      })
    })

  const gradientArrows: GradientArrowSpec[] = (rollout?.result?.gradients ?? [])
    .slice(0, 24)
    .map((g, i): GradientArrowSpec | null => {
      const from = nodeMap.get(g.source)
      const to = nodeMap.get(g.target)
      if (!from || !to) return null
      const sign = g.sign === 'negative' ? -1 : 1
      return {
        id: `grad:${i}`,
        from: new THREE.Vector3(from.x, from.y, 0),
        to: new THREE.Vector3(to.x, to.y, 0),
        color: sign > 0 ? '#c8d672' : '#d68a72',
        strength: Math.abs(g.strength),
      }
    })
    .filter((g): g is GradientArrowSpec => g !== null)

  const bounds = ringRadius + 2.5
  return {
    nodes,
    edges,
    entityHalos,
    branchTrails,
    gradientArrows,
    horizon,
    bounds,
    stats: { nodes: nodes.length, edges: edges.length, branches: rollout?.result?.branches.length ?? 0, horizon },
  }
}

export function familyColor(family: string): string {
  switch (family) {
    case 'observation': return '#d6a85a'
    case 'state':       return '#e6e6e3'
    case 'memory':      return '#9a8fa8'
    case 'action':      return '#a89a6f'
    case 'residual':    return '#6e6e6c'
    default:            return '#e6e6e3'
  }
}

export function estimateDrift(values: number[], t: number): number {
  if (values.length < 2) return 0
  const i = Math.min(t, values.length - 1)
  const j = Math.max(0, i - 1)
  return values[i] - values[j]
}
