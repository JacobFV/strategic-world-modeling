import { OrbitControls, Text } from '@react-three/drei'
import { Canvas } from '@react-three/fiber'
import { useMemo } from 'react'
import * as THREE from 'three'
import type { CompiledArtifact, RolloutBranch, SparseFieldFrame, TopologyEdge } from '../types'

interface Props {
  artifact?: CompiledArtifact
  frames: SparseFieldFrame[]
  branches?: RolloutBranch[]
  timeCursor: number
  onSelect: (obj: { kind: string; id: string; label?: string; data?: unknown }) => void
}

export function TimeGraph3D({ artifact, frames, branches = [], timeCursor, onSelect }: Props) {
  const graph = useMemo(() => buildGraph(artifact, frames, branches), [artifact, frames, branches])
  return (
    <div className="sceneWrap" data-testid="time-graph">
      <Canvas camera={{ position: [0, -18, 14], fov: 48 }} dpr={[1, 1.75]}>
        <color attach="background" args={['#07100f']} />
        <ambientLight intensity={0.75} />
        <directionalLight position={[6, -8, 10]} intensity={1.4} />
        <gridHelper args={[28, 28, '#27524b', '#12302c']} position={[0, 0, timeCursor]} rotation={[Math.PI / 2, 0, 0]} />
        {graph.edges.map((e) => (
          <EdgeLine key={e.id} edge={e} activeT={timeCursor} onSelect={onSelect} />
        ))}
        {graph.trails.map((trail) => (
          <Trail key={trail.id} points={trail.points} color={trail.color} opacity={trail.opacity} />
        ))}
        {graph.nodes.map((n) => (
          <NodeGlyph key={n.id} node={n} activeT={timeCursor} onSelect={onSelect} />
        ))}
        <Text position={[-12, 8.5, timeCursor + 0.2]} fontSize={0.42} color="#9fd8c9" anchorX="left">
          t={timeCursor}
        </Text>
        <OrbitControls makeDefault enableDamping dampingFactor={0.08} />
      </Canvas>
      <div className="sceneLegend">
        <span><i className="dot topology" /> topology</span>
        <span><i className="dot gradient" /> gradient</span>
        <span><i className="dot ghost" /> ghost trail</span>
      </div>
    </div>
  )
}

interface GraphNode {
  id: string
  label: string
  entity: string
  x: number
  y: number
  values: number[]
}

interface GraphEdge {
  id: string
  source: GraphNode
  target: GraphNode
  kind: string
  label?: string
  strength: number
}

function buildGraph(artifact?: CompiledArtifact, frames: SparseFieldFrame[] = [], branches: RolloutBranch[] = []) {
  const fields = artifact?.field_registry ?? []
  const byEntity = new Map<string, number>()
  for (const f of fields) byEntity.set(f.entity_id, byEntity.size)
  const entityCount = Math.max(byEntity.size, 1)
  const nodes: GraphNode[] = fields.slice(0, 72).map((f, i) => {
    const ei = byEntity.get(f.entity_id) ?? 0
    const angle = (ei / entityCount) * Math.PI * 2
    const local = i % 9
    const radius = 3.2 + local * 0.32
    const values = frames.map((fr) => Number(fr.values.find((v) => v.field_path === f.path)?.value ?? 0))
    return {
      id: f.path,
      label: f.label,
      entity: f.entity_id,
      x: Math.cos(angle) * radius + Math.cos(local) * 0.55,
      y: Math.sin(angle) * radius + Math.sin(local) * 0.55,
      values,
    }
  })
  const nodeMap = new Map(nodes.map((n) => [n.id, n]))
  const topo = artifact?.topology ?? []
  const edges: GraphEdge[] = topo
    .map((e: TopologyEdge) => {
      const source = nodeMap.get(e.source)
      const target = nodeMap.get(e.target)
      if (!source || !target) return null
      return { id: e.id, source, target, kind: e.kind, label: e.label, strength: e.confidence ?? 0.45 }
    })
    .filter(Boolean)
    .slice(0, 120) as GraphEdge[]
  const trails = branches.flatMap((b, i) =>
    fields.slice(0, 12).map((f, j) => {
      const base = nodeMap.get(f.path)
      if (!base) return { id: '', points: [], color: '#fff', opacity: 0 }
      return {
        id: `${b.id}:${f.path}`,
        color: ['#67e8f9', '#fbbf24', '#f472b6', '#a7f3d0', '#c4b5fd'][i % 5],
        opacity: 0.12 + Math.min(0.35, b.probability * 0.4),
        points: b.representative_frames.map((fr, t) => {
          const v = Number(fr.values.find((x) => x.field_path === f.path)?.value ?? 0)
          return new THREE.Vector3(base.x + v * 0.8 + i * 0.18, base.y + Math.sin(t + j) * 0.08, t)
        }),
      }
    }),
  ).filter((t) => t.id)
  return { nodes, edges, trails }
}

function NodeGlyph({ node, activeT, onSelect }: { node: GraphNode; activeT: number; onSelect: Props['onSelect'] }) {
  const value = node.values[Math.min(activeT, node.values.length - 1)] ?? 0
  const z = activeT
  const color = value >= 0 ? '#34d399' : '#fb7185'
  return (
    <group position={[node.x + value * 0.55, node.y, z]}>
      <mesh onClick={(e) => { e.stopPropagation(); onSelect({ kind: 'field', id: node.id, label: node.label, data: node }) }}>
        <sphereGeometry args={[0.16 + Math.min(0.16, Math.abs(value) * 0.08), 18, 18]} />
        <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.25} roughness={0.42} />
      </mesh>
      <Text position={[0.2, 0.12, 0]} fontSize={0.16} color="#d7fff5" anchorX="left" maxWidth={2.2}>
        {node.label}
      </Text>
    </group>
  )
}

function EdgeLine({ edge, activeT, onSelect }: { edge: GraphEdge; activeT: number; onSelect: Props['onSelect'] }) {
  const obj = useMemo(() => {
    const points = [new THREE.Vector3(edge.source.x, edge.source.y, activeT), new THREE.Vector3(edge.target.x, edge.target.y, activeT)]
    const geom = new THREE.BufferGeometry().setFromPoints(points)
    const color = edge.kind === 'interaction' ? '#fbbf24' : '#5eead4'
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.22 + edge.strength * 0.45 }))
  }, [edge, activeT])
  return (
    <primitive object={obj} onClick={(e: { stopPropagation: () => void }) => { e.stopPropagation(); onSelect({ kind: 'edge', id: edge.id, label: edge.label ?? edge.id, data: edge }) }} />
  )
}

function Trail({ points, color, opacity }: { points: THREE.Vector3[]; color: string; opacity: number }) {
  const obj = useMemo(() => {
    const geom = new THREE.BufferGeometry().setFromPoints(points)
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color, transparent: true, opacity }))
  }, [points, color, opacity])
  if (points.length < 2) return null
  return (
    <primitive object={obj} />
  )
}
