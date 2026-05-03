import { OrbitControls, Text } from '@react-three/drei'
import { Canvas } from '@react-three/fiber'
import { useMemo } from 'react'
import * as THREE from 'three'
import {
  buildGraph,
  estimateDrift,
  familyColor,
  type BranchTrailSpec,
  type EntityHaloSpec,
  type GradientArrowSpec,
  type GraphEdge,
  type GraphNode,
} from '../lib/graph'
import type { Overlay, Selection } from '../lib/store'
import type { CompiledArtifact, RolloutRun, SparseFieldFrame } from '../types'

interface Props {
  artifact?: CompiledArtifact
  frames: SparseFieldFrame[]
  rollout?: RolloutRun
  overlays: Record<Overlay, boolean>
  timeCursor: number
  onTimeCursor: (t: number) => void
  onSelect: (sel: Selection) => void
}

export function TimeGraph3D({ artifact, frames, rollout, overlays, timeCursor, onTimeCursor, onSelect }: Props) {
  const graph = useMemo(() => buildGraph(artifact, frames, rollout), [artifact, frames, rollout])
  const horizon = Math.max(graph.horizon, 1)
  return (
    <div className="sceneWrap" data-testid="time-graph">
      <Canvas camera={{ position: [graph.bounds * 0.9, -graph.bounds * 1.4, horizon * 1.1], fov: 46 }} dpr={[1, 1.75]}>
        <color attach="background" args={['#060606']} />
        <ambientLight intensity={0.55} />
        <directionalLight position={[8, -10, 14]} intensity={1.0} />
        <hemisphereLight args={['#1a1a1a', '#000000', 0.4]} />

        <gridHelper
          args={[graph.bounds * 2.4, 24, '#1c1c1c', '#141414']}
          position={[0, 0, timeCursor]}
          rotation={[Math.PI / 2, 0, 0]}
          onClick={(e) => {
            e.stopPropagation()
            const z = (e.point as THREE.Vector3).z
            onTimeCursor(Math.max(0, Math.min(horizon - 1, Math.round(z))))
          }}
        />
        <TimeAxis horizon={horizon} bounds={graph.bounds} />

        {graph.entityHalos.map((h) => (
          <EntityHalo key={h.id} halo={h} horizon={horizon} onSelect={onSelect} />
        ))}

        {overlays.topology && graph.edges.map((edge) => (
          <TopologyEdgeBand key={edge.id} edge={edge} timeCursor={timeCursor} onSelect={onSelect} />
        ))}

        {graph.nodes.map((n) => (
          <NodeTrajectory
            key={n.id}
            node={n}
            timeCursor={timeCursor}
            horizon={horizon}
            showTendency={overlays.tendencies}
            showCoverage={overlays.coverage}
            onSelect={onSelect}
          />
        ))}

        {overlays.branches && graph.branchTrails.map((trail) => (
          <BranchTrail key={trail.id} trail={trail} onSelect={onSelect} />
        ))}

        {overlays.gradients && graph.gradientArrows.map((g) => (
          <GradientArrow key={g.id} arrow={g} timeCursor={timeCursor} />
        ))}

        <Text position={[-graph.bounds * 1.05, graph.bounds * 0.9, timeCursor + 0.25]} fontSize={0.32} color="#6e6e6c" anchorX="left">
          t{String(timeCursor).padStart(2, '0')}
        </Text>
        <OrbitControls makeDefault enableDamping dampingFactor={0.08} />
      </Canvas>
      <SceneLegend stats={graph.stats} />
    </div>
  )
}

function NodeTrajectory({
  node,
  timeCursor,
  horizon,
  showTendency,
  showCoverage,
  onSelect,
}: {
  node: GraphNode
  timeCursor: number
  horizon: number
  showTendency: boolean
  showCoverage: boolean
  onSelect: (sel: Selection) => void
}) {
  const trajectory = useMemo(() => {
    const points: THREE.Vector3[] = []
    for (let t = 0; t < horizon; t++) points.push(new THREE.Vector3(node.x, node.y, t))
    const geom = new THREE.BufferGeometry().setFromPoints(points)
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color: familyColor(node.family), transparent: true, opacity: 0.32 }))
  }, [node, horizon])

  const value = node.values[Math.min(timeCursor, node.values.length - 1)] ?? 0
  const observedNow = node.observed[Math.min(timeCursor, node.observed.length - 1)] ?? false
  const color = familyColor(node.family)
  const radius = 0.13 + Math.min(0.18, Math.abs(value) * 0.12)
  const tendency = showTendency ? estimateDrift(node.values, timeCursor) : 0

  return (
    <group>
      <primitive object={trajectory} />
      {node.values.map((v, t) => (
        <mesh key={t} position={[node.x, node.y, t]}>
          <sphereGeometry args={[0.05 + Math.min(0.06, Math.abs(v) * 0.05), 8, 8]} />
          <meshBasicMaterial
            color={v >= 0 ? '#c8d672' : '#d68a72'}
            transparent
            opacity={showCoverage ? (node.observed[t] ? 0.95 : 0.18) : 0.5}
          />
        </mesh>
      ))}
      <group position={[node.x, node.y, timeCursor]}>
        <mesh
          onClick={(e) => {
            e.stopPropagation()
            onSelect({ kind: 'field', id: node.id, label: node.label, data: node })
          }}
        >
          <sphereGeometry args={[radius, 18, 18]} />
          <meshStandardMaterial color={color} emissive={color} emissiveIntensity={observedNow ? 0.6 : 0.2} roughness={0.42} />
        </mesh>
        {showTendency && Math.abs(tendency) > 1e-3 && (
          <mesh position={[0, 0, 0.35]} rotation={[tendency > 0 ? 0 : Math.PI, 0, 0]}>
            <coneGeometry args={[0.08, 0.22, 10]} />
            <meshBasicMaterial color={tendency > 0 ? '#c8d672' : '#d68a72'} />
          </mesh>
        )}
        <Text position={[0.22, 0.14, 0]} fontSize={0.13} color="#a6a6a3" anchorX="left" maxWidth={2.4}>
          {node.label}
        </Text>
      </group>
    </group>
  )
}

function TopologyEdgeBand({
  edge,
  timeCursor,
  onSelect,
}: {
  edge: GraphEdge
  timeCursor: number
  onSelect: (sel: Selection) => void
}) {
  const obj = useMemo(() => {
    const start = new THREE.Vector3(edge.source.x, edge.source.y, timeCursor)
    const end = new THREE.Vector3(edge.target.x, edge.target.y, timeCursor)
    const geom = new THREE.BufferGeometry().setFromPoints([start, end])
    const color = edge.sign === 'negative' ? '#d68a72' : edge.sign === 'positive' ? '#c8d672' : '#3f3f3d'
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.18 + edge.strength * 0.45 }))
  }, [edge, timeCursor])
  return (
    <primitive
      object={obj}
      onClick={(e: { stopPropagation: () => void }) => {
        e.stopPropagation()
        onSelect({ kind: 'edge', id: edge.id, label: edge.label ?? edge.id, data: edge })
      }}
    />
  )
}

function EntityHalo({
  halo,
  horizon,
  onSelect,
}: {
  halo: EntityHaloSpec
  horizon: number
  onSelect: (sel: Selection) => void
}) {
  const ring = useMemo(() => {
    const pts: THREE.Vector3[] = []
    const segs = 36
    for (let i = 0; i <= segs; i++) {
      const a = (i / segs) * Math.PI * 2
      pts.push(new THREE.Vector3(halo.cx + Math.cos(a) * halo.r, halo.cy + Math.sin(a) * halo.r, 0))
    }
    const geom = new THREE.BufferGeometry().setFromPoints(pts)
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color: '#2a2a2a', transparent: true, opacity: 0.7 }))
  }, [halo])
  return (
    <group>
      <primitive object={ring} />
      <Text
        position={[halo.cx, halo.cy + halo.r + 0.35, 0]}
        fontSize={0.2}
        color="#8a8a87"
        anchorX="center"
        onClick={(e) => {
          e.stopPropagation()
          onSelect({ kind: 'entity', id: halo.id, label: halo.label, data: halo })
        }}
      >
        {halo.label}
      </Text>
      <mesh position={[halo.cx, halo.cy, horizon - 0.5]} rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[halo.r * 0.98, halo.r * 1.0, 36]} />
        <meshBasicMaterial color="#2a2a2a" transparent opacity={0.4} side={THREE.DoubleSide} />
      </mesh>
    </group>
  )
}

function BranchTrail({ trail, onSelect }: { trail: BranchTrailSpec; onSelect: (sel: Selection) => void }) {
  const obj = useMemo(() => {
    if (trail.points.length < 2) return null
    const geom = new THREE.BufferGeometry().setFromPoints(trail.points)
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color: trail.color, transparent: true, opacity: 0.18 + trail.probability * 0.5 }))
  }, [trail])
  if (!obj) return null
  return (
    <primitive
      object={obj}
      onClick={(e: { stopPropagation: () => void }) => {
        e.stopPropagation()
        onSelect({ kind: 'branch', id: trail.id.split(':')[0], label: trail.label, data: trail.data })
      }}
    />
  )
}

function GradientArrow({ arrow, timeCursor }: { arrow: GradientArrowSpec; timeCursor: number }) {
  const obj = useMemo(() => {
    const start = arrow.from.clone().setZ(timeCursor)
    const end = arrow.to.clone().setZ(timeCursor)
    const geom = new THREE.BufferGeometry().setFromPoints([start, end])
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color: arrow.color, transparent: true, opacity: 0.4 + arrow.strength * 0.4 }))
  }, [arrow, timeCursor])
  return <primitive object={obj} />
}

function TimeAxis({ horizon, bounds }: { horizon: number; bounds: number }) {
  const obj = useMemo(() => {
    const pts = [new THREE.Vector3(-bounds, -bounds, 0), new THREE.Vector3(-bounds, -bounds, horizon)]
    const geom = new THREE.BufferGeometry().setFromPoints(pts)
    return new THREE.Line(geom, new THREE.LineBasicMaterial({ color: '#2a2a2a' }))
  }, [horizon, bounds])
  return <primitive object={obj} />
}

function SceneLegend({ stats }: { stats: { nodes: number; edges: number; branches: number; horizon: number } }) {
  return (
    <div className="sceneLegend">
      <span>{stats.nodes} fields</span>
      <span className="sep" />
      <span>{stats.edges} edges</span>
      <span className="sep" />
      <span>{stats.branches} branches</span>
      <span className="sep" />
      <span>h{stats.horizon}</span>
    </div>
  )
}
