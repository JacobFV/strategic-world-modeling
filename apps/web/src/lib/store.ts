import { create } from 'zustand'
import type { RolloutRun, WorldInstance, WorldModelRecord } from '../types'

export type MainTab =
  | { id: string; kind: 'world'; label: string; instanceId: string }
  | { id: string; kind: 'rollout-tree'; label: string; rolloutId: string }
  | { id: string; kind: 'canvas'; label: string }
  | { id: string; kind: 'evidence'; label: string }
  | { id: string; kind: 'eval'; label: string }

export type RightTab = 'chat' | 'model' | 'structure' | 'examples' | 'fineTune' | 'rollouts' | 'inspector'

interface AppState {
  models: WorldModelRecord[]
  selectedModelId?: string
  instances: WorldInstance[]
  rollouts: RolloutRun[]
  mainTabs: MainTab[]
  activeMainTabId?: string
  rightTab: RightTab
  timeCursor: number
  selectedObject?: { kind: string; id: string; label?: string; data?: unknown }
  setModels: (models: WorldModelRecord[]) => void
  setSelectedModel: (id: string) => void
  setInstances: (instances: WorldInstance[]) => void
  setRollouts: (rollouts: RolloutRun[]) => void
  openTab: (tab: MainTab) => void
  setActiveTab: (id: string) => void
  setRightTab: (tab: RightTab) => void
  setTimeCursor: (t: number) => void
  selectObject: (obj?: AppState['selectedObject']) => void
}

export const useAppStore = create<AppState>((set) => ({
  models: [],
  instances: [],
  rollouts: [],
  mainTabs: [{ id: 'canvas', kind: 'canvas', label: 'Canvas' }],
  activeMainTabId: 'canvas',
  rightTab: 'chat',
  timeCursor: 0,
  setModels: (models) => set({ models, selectedModelId: models[0]?.id }),
  setSelectedModel: (id) => set({ selectedModelId: id }),
  setInstances: (instances) =>
    set((state) => ({
      instances,
      mainTabs: state.mainTabs.some((t) => t.kind === 'world')
        ? state.mainTabs
        : instances[0]
          ? [{ id: `world:${instances[0].id}`, kind: 'world', label: instances[0].name, instanceId: instances[0].id }, ...state.mainTabs]
          : state.mainTabs,
      activeMainTabId: state.activeMainTabId ?? (instances[0] ? `world:${instances[0].id}` : 'canvas'),
    })),
  setRollouts: (rollouts) => set({ rollouts }),
  openTab: (tab) =>
    set((state) => ({
      mainTabs: state.mainTabs.some((t) => t.id === tab.id) ? state.mainTabs : [...state.mainTabs, tab],
      activeMainTabId: tab.id,
    })),
  setActiveTab: (id) => set({ activeMainTabId: id }),
  setRightTab: (tab) => set({ rightTab: tab }),
  setTimeCursor: (t) => set({ timeCursor: t }),
  selectObject: (selectedObject) => set({ selectedObject, rightTab: 'inspector' }),
}))

