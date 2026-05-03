import { create } from 'zustand'
import type { AgentPatch, DynamicsExample, RolloutBranch, RolloutRun, WorldInstance, WorldModelRecord } from '../types'
import type { EntityHaloSpec, GraphEdge, GraphNode } from './graph'

export type Overlay = 'topology' | 'tendencies' | 'gradients' | 'branches' | 'coverage'

export type Selection =
  | { kind: 'field'; id: string; label: string; data?: GraphNode }
  | { kind: 'entity'; id: string; label: string; data?: EntityHaloSpec }
  | { kind: 'edge'; id: string; label: string; data?: GraphEdge }
  | { kind: 'branch'; id: string; label: string; data?: RolloutBranch }
  | { kind: 'example'; id: string; label: string }
  | { kind: 'class'; id: string; label: string }

export interface TimelineMarker {
  t: number
  label?: string
}

interface AppState {
  models: WorldModelRecord[]
  selectedModelId?: string
  instances: WorldInstance[]
  activeInstanceId?: string
  examples: DynamicsExample[]
  rollouts: RolloutRun[]
  activeRolloutId?: string
  patches: AgentPatch[]
  overlays: Record<Overlay, boolean>
  timeCursor: number
  markers: TimelineMarker[]
  selection?: Selection
  busy?: { label: string; detail?: string }
  setModels: (models: WorldModelRecord[]) => void
  setSelectedModel: (id: string) => void
  setInstances: (instances: WorldInstance[]) => void
  setActiveInstance: (id: string) => void
  setExamples: (examples: DynamicsExample[]) => void
  pushRollout: (run: RolloutRun) => void
  setActiveRollout: (id?: string) => void
  pushPatch: (patch: AgentPatch) => void
  toggleOverlay: (key: Overlay) => void
  setTimeCursor: (t: number) => void
  toggleMarker: (t: number) => void
  clearMarkers: () => void
  select: (sel?: Selection) => void
  setBusy: (busy?: AppState['busy']) => void
}

export const useAppStore = create<AppState>((set) => ({
  models: [],
  instances: [],
  examples: [],
  rollouts: [],
  patches: [],
  overlays: { topology: true, tendencies: false, gradients: false, branches: true, coverage: false },
  timeCursor: 0,
  markers: [],
  setModels: (models) =>
    set((state) => ({
      models,
      selectedModelId: state.selectedModelId && models.some((m) => m.id === state.selectedModelId) ? state.selectedModelId : models[0]?.id,
    })),
  setSelectedModel: (id) => set({ selectedModelId: id }),
  setInstances: (instances) =>
    set((state) => ({
      instances,
      activeInstanceId: state.activeInstanceId && instances.some((i) => i.id === state.activeInstanceId) ? state.activeInstanceId : instances[0]?.id,
    })),
  setActiveInstance: (id) => set({ activeInstanceId: id }),
  setExamples: (examples) => set({ examples }),
  pushRollout: (run) => set((s) => ({ rollouts: [run, ...s.rollouts.filter((r) => r.id !== run.id)], activeRolloutId: run.id })),
  setActiveRollout: (id) => set({ activeRolloutId: id }),
  pushPatch: (patch) => set((s) => ({ patches: [patch, ...s.patches] })),
  toggleOverlay: (key) => set((s) => ({ overlays: { ...s.overlays, [key]: !s.overlays[key] } })),
  setTimeCursor: (t) => set({ timeCursor: t }),
  toggleMarker: (t) =>
    set((s) => ({
      markers: s.markers.some((m) => m.t === t)
        ? s.markers.filter((m) => m.t !== t)
        : [...s.markers, { t }].sort((a, b) => a.t - b.t),
    })),
  clearMarkers: () => set({ markers: [] }),
  select: (selection) => set({ selection }),
  setBusy: (busy) => set({ busy }),
}))
