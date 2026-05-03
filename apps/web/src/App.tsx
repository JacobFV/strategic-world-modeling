import { useCallback, useEffect, useMemo } from 'react'
import { ChatDock } from './components/ChatDock'
import { Inspector } from './components/Inspector'
import { OverlayBar } from './components/OverlayBar'
import { TimeGraph3D } from './components/TimeGraph3D'
import { Timeline } from './components/Timeline'
import { TopBar } from './components/TopBar'
import type { Stage } from './components/TopBar'
import { api } from './lib/api'
import { pollJob } from './lib/poll'
import { useAppStore } from './lib/store'
import type { AgentPatch, RolloutRun, WorldSchemaSpec } from './types'
import './styles/app.css'

export default function App() {
  const store = useAppStore()
  const selectedModel = store.models.find((m) => m.id === store.selectedModelId)
  const artifact = selectedModel?.compiled_artifact?.artifact
  const activeInstance = store.instances.find((i) => i.id === store.activeInstanceId) ?? store.instances[0]
  const activeRollout = store.rollouts.find((r) => r.id === store.activeRolloutId) ?? store.rollouts[0]

  const frames = useMemo(
    () => activeRollout?.result?.frames ?? activeInstance?.decoded_frames ?? activeInstance?.initial_condition ?? [],
    [activeRollout, activeInstance],
  )
  const horizon = Math.max(artifact?.time_steps ?? 12, frames.length)
  const observedAt = useMemo(
    () => Array.from({ length: horizon }, (_, t) => Boolean(frames[t]?.values?.length)),
    [frames, horizon],
  )

  const refresh = useCallback(async (modelId?: string) => {
    const models = await api.worldModels()
    store.setModels(models)
    const id = modelId ?? store.selectedModelId ?? models[0]?.id
    if (!id) return
    store.setSelectedModel(id)
    const full = await api.worldModel(id)
    store.setModels(models.map((m) => (m.id === id ? full : m)))
    store.setExamples(await api.examples(id))
    let instances = await api.instances(id)
    if (instances.length === 0 && full.compiled_artifact?.artifact?.field_registry?.length) {
      const firstField = full.compiled_artifact.artifact.field_registry[0].path
      await api.createInstance(id, 'Baseline world', [
        { t: 0, values: [{ field_path: firstField, value: 0.25, confidence: 1 }] },
      ])
      instances = await api.instances(id)
    }
    store.setInstances(instances)
  }, [store])

  useEffect(() => { void refresh() }, [])

  const withBusy = useCallback(async <T,>(label: string, fn: () => Promise<T>): Promise<T> => {
    store.setBusy({ label })
    try { return await fn() } finally { store.setBusy(undefined) }
  }, [store])

  const compile = useCallback(() => {
    if (!selectedModel) return Promise.resolve()
    return withBusy('Compiling', async () => {
      await api.compile(selectedModel.id)
      await refresh(selectedModel.id)
    })
  }, [selectedModel, withBusy, refresh])

  const createExample = useCallback(async () => {
    if (!selectedModel || !artifact?.field_registry.length) return
    const f0 = artifact.field_registry[0].path
    const f1 = artifact.field_registry[1]?.path ?? f0
    await api.createExample(selectedModel.id, {
      title: `Sparse dynamic ${store.examples.length + 1}`,
      context: 'User-authored sparse example: partial fields only.',
      observed_frames: [
        { t: 0, values: [{ field_path: f0, value: 0.15, confidence: 1 }] },
        { t: 2, values: [{ field_path: f1, value: 0.42, confidence: 0.8 }] },
      ],
    })
    await refresh(selectedModel.id)
  }, [selectedModel, artifact, store.examples.length, refresh])

  const train = useCallback(() => {
    if (!selectedModel) return Promise.resolve()
    return withBusy('Training', async () => {
      const job = await api.train(selectedModel.id, store.examples.map((e) => e.id))
      await pollJob(job.id, api.trainingJob)
      await refresh(selectedModel.id)
    })
  }, [selectedModel, store.examples, withBusy, refresh])

  const runRollout = useCallback((instanceId: string) => {
    if (!selectedModel) return Promise.resolve()
    return withBusy('Rolling out', async () => {
      const run = await api.rollout(selectedModel.id, instanceId)
      const done = await pollJob<RolloutRun>(run.id, api.rolloutRun)
      store.pushRollout(done)
    })
  }, [selectedModel, store, withBusy])

  const applyPatch = useCallback(async (patchId: string) => {
    await api.applyPatch(patchId)
    await refresh(selectedModel?.id)
  }, [selectedModel?.id, refresh])

  const saveSchema = useCallback(async (schema: WorldSchemaSpec) => {
    if (!selectedModel) return
    await api.saveSchema(selectedModel.id, schema)
    await refresh(selectedModel.id)
  }, [selectedModel, refresh])

  const chat = useCallback(async (message: string): Promise<AgentPatch> => {
    if (!selectedModel) {
      return { id: 'no_model', summary: 'Select or create a model first.', status: 'proposed', operations: [] }
    }
    return api.chat(selectedModel.id, message)
  }, [selectedModel])

  const stages = useMemo<Stage[]>(() => buildStages({
    selectedModel,
    artifact,
    examples: store.examples,
    activeRollout,
    activeInstance,
    busy: store.busy?.label,
    actions: { compile, createExample, train, runRollout },
  }), [selectedModel, artifact, store.examples, activeRollout, activeInstance, store.busy, compile, createExample, train, runRollout])

  return (
    <div className="appShell">
      <TopBar
        models={store.models}
        selectedId={store.selectedModelId}
        onSelect={(id) => void refresh(id)}
        onCreate={async () => {
          const m = await api.createWorldModel('New Dynamic World')
          await refresh(m.id)
        }}
        stages={stages}
        busy={store.busy?.label}
      />
      <main className="workspace">
        <section className="canvasArea">
          <OverlayBar overlays={store.overlays} onToggle={store.toggleOverlay} />
          <TimeGraph3D
            artifact={artifact}
            frames={frames}
            rollout={activeRollout}
            overlays={store.overlays}
            timeCursor={store.timeCursor}
            onTimeCursor={store.setTimeCursor}
            onSelect={store.select}
          />
          <Timeline
            max={horizon}
            value={store.timeCursor}
            observedAt={observedAt}
            markers={store.markers}
            onChange={store.setTimeCursor}
            onToggleMarker={store.toggleMarker}
          />
        </section>
        <aside className="rightPane">
          <Inspector
            model={selectedModel}
            artifact={artifact}
            selection={store.selection}
            instance={activeInstance}
            rollout={activeRollout}
            examples={store.examples}
            timeCursor={store.timeCursor}
            onCreateExample={() => void createExample()}
            onSchemaChange={(s) => void saveSchema(s)}
            onTrain={() => void train()}
            onRollout={(id) => void runRollout(id)}
            onCompile={() => void compile()}
            onSelect={store.select}
          />
          <ChatDock
            patches={store.patches}
            selection={store.selection}
            hasModel={Boolean(selectedModel)}
            onChat={chat}
            onApplyPatch={applyPatch}
            onPushPatch={store.pushPatch}
          />
        </aside>
      </main>
    </div>
  )
}

interface StageInputs {
  selectedModel?: ReturnType<typeof useAppStore.getState>['models'][number]
  artifact?: NonNullable<ReturnType<typeof useAppStore.getState>['models'][number]['compiled_artifact']>['artifact']
  examples: ReturnType<typeof useAppStore.getState>['examples']
  activeRollout?: RolloutRun
  activeInstance?: ReturnType<typeof useAppStore.getState>['instances'][number]
  busy?: string
  actions: {
    compile: () => Promise<unknown>
    createExample: () => Promise<unknown>
    train: () => Promise<unknown>
    runRollout: (id: string) => Promise<unknown>
  }
}

function buildStages({ selectedModel, artifact, examples, activeRollout, activeInstance, busy, actions }: StageInputs): Stage[] {
  const schema = selectedModel?.active_schema
  return [
    {
      key: 'schema',
      label: 'Schema',
      status: schema?.classes?.length ? 'done' : 'todo',
      detail: schema ? `${schema.classes.length} classes · ${schema.entities.length} entities` : 'no classes',
    },
    {
      key: 'examples',
      label: 'Examples',
      status: examples.length > 0 ? 'done' : 'todo',
      detail: `${examples.length} sparse`,
      onClick: artifact ? () => void actions.createExample() : undefined,
    },
    {
      key: 'compiled',
      label: 'Compile',
      status: busy === 'Compiling' ? 'doing' : selectedModel?.compile_status === 'compiled' ? 'done' : 'todo',
      detail: artifact ? `d=${artifact.d_model} h=${artifact.time_steps}` : 'uncompiled',
      onClick: selectedModel ? () => void actions.compile() : undefined,
    },
    {
      key: 'checkpoint',
      label: 'Fine tune',
      status: busy === 'Training' ? 'doing' : selectedModel?.current_checkpoint_id ? 'done' : 'todo',
      detail: selectedModel?.current_checkpoint_id ?? 'no checkpoint',
      onClick: selectedModel && examples.length > 0 ? () => void actions.train() : undefined,
    },
    {
      key: 'rollout',
      label: 'Rollout',
      status: busy === 'Rolling out' ? 'doing' : activeRollout ? 'done' : 'todo',
      detail: activeRollout ? `${activeRollout.result?.branches.length ?? 0} branches` : 'no run',
      onClick: activeInstance ? () => void actions.runRollout(activeInstance.id) : undefined,
    },
  ]
}
