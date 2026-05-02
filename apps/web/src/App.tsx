import { useEffect, useMemo, useState } from 'react'
import { Header } from './components/Header'
import { HelpModal } from './components/HelpModal'
import { MainTabs } from './components/MainTabs'
import { RightSidebar } from './components/RightSidebar'
import { TimeGraph3D } from './components/TimeGraph3D'
import { Timeline } from './components/Timeline'
import { api } from './lib/api'
import type { RightTab } from './lib/store'
import { useAppStore } from './lib/store'
import type { AgentPatch, CompiledArtifact, DynamicsExample, RolloutRun, WorldModelRecord } from './types'
import './styles/app.css'

export default function App() {
  const store = useAppStore()
  const [examples, setExamples] = useState<DynamicsExample[]>([])
  const [busy, setBusy] = useState<string | null>(null)
  const [showHelp, setShowHelp] = useState(false)
  const selectedModel = store.models.find((m) => m.id === store.selectedModelId)
  const artifact = selectedModel?.compiled_artifact?.artifact as CompiledArtifact | undefined

  async function refresh(modelId = store.selectedModelId) {
    const models = await api.worldModels()
    store.setModels(models)
    const id = modelId ?? models[0]?.id
    if (!id) return
    store.setSelectedModel(id)
    const full = await api.worldModel(id)
    store.setModels(models.map((m) => (m.id === id ? full : m)))
    setExamples(await api.examples(id))
    let instances = await api.instances(id)
    if (instances.length === 0) {
      const firstField = full.compiled_artifact?.artifact?.field_registry?.[0]?.path ?? 'actor_a.belief'
      await api.createInstance(id, 'Baseline world', [{ t: 0, values: [{ field_path: firstField, value: 0.25, confidence: 1 }] }])
      instances = await api.instances(id)
    }
    store.setInstances(instances)
  }

  useEffect(() => { void refresh() }, [])

  const activeTab = store.mainTabs.find((t) => t.id === store.activeMainTabId)
  const activeInstance = activeTab?.kind === 'world' ? store.instances.find((i) => i.id === activeTab.instanceId) : store.instances[0]
  const activeRollout = store.rollouts[0]
  const frames = useMemo(() => activeRollout?.result?.frames ?? activeInstance?.decoded_frames ?? activeInstance?.initial_condition ?? [], [activeRollout, activeInstance])
  const maxTime = Math.max(artifact?.time_steps ?? 12, frames.length)

  async function compile() {
    if (!selectedModel) return
    setBusy('Compiling')
    await api.compile(selectedModel.id)
    await refresh(selectedModel.id)
    setBusy(null)
  }

  async function createExample() {
    if (!selectedModel || !artifact?.field_registry.length) return
    const f0 = artifact.field_registry[0].path
    const f1 = artifact.field_registry[1]?.path ?? f0
    await api.createExample(selectedModel.id, {
      title: `Sparse dynamic ${examples.length + 1}`,
      context: 'User-authored sparse example: partial fields only.',
      observed_frames: [
        { t: 0, values: [{ field_path: f0, value: 0.15, confidence: 1 }] },
        { t: 2, values: [{ field_path: f1, value: 0.42, confidence: 0.8 }] },
      ],
    })
    await refresh(selectedModel.id)
  }

  async function train() {
    if (!selectedModel) return
    setBusy('Training')
    const job = await api.train(selectedModel.id, examples.map((e) => e.id))
    await pollJob(job.id as string, api.trainingJob)
    await refresh(selectedModel.id)
    setBusy(null)
  }

  async function runRollout(instanceId: string) {
    if (!selectedModel) return
    setBusy('Rolling out')
    const run = await api.rollout(selectedModel.id, instanceId)
    const done = await pollJob<RolloutRun>(run.id, api.rolloutRun)
    store.setRollouts([done, ...store.rollouts])
    store.openTab({ id: `rollout:${done.id}`, kind: 'rollout-tree', label: 'Rollout tree', rolloutId: done.id })
    setBusy(null)
  }

  function goToWorkflowStep(step: WorkflowStep) {
    store.setRightTab(step.rightTab)
    if (step.mainTab === 'canvas') {
      store.setActiveTab('canvas')
      return
    }
    if (step.mainTab === 'evidence') {
      store.openTab({ id: 'evidence', kind: 'evidence', label: 'Evidence' })
      return
    }
    if (step.mainTab === 'world' && activeInstance) {
      store.openTab({ id: `world:${activeInstance.id}`, kind: 'world', label: activeInstance.name, instanceId: activeInstance.id })
    }
  }

  return (
    <div className="appShell">
      <Header
        models={store.models}
        selectedId={store.selectedModelId}
        onSelect={(id) => void refresh(id)}
        onCreate={async () => { const m = await api.createWorldModel('New Dynamic World'); await refresh(m.id) }}
        onCompile={() => void compile()}
        onHelp={() => setShowHelp(true)}
      />
      <main className="workspace">
        <section className="mainArea">
          <WorkflowRail
            activeRightTab={store.rightTab}
            compileStatus={selectedModel?.compile_status}
            hasExamples={examples.length > 0}
            hasCheckpoint={Boolean(selectedModel?.current_checkpoint_id)}
            onStep={goToWorkflowStep}
          />
          <MainTabs tabs={store.mainTabs} activeId={store.activeMainTabId} onActive={store.setActiveTab} />
          <div className="tabContent">
            {activeTab?.kind === 'canvas' ? (
              <CanvasArtifact artifact={artifact} />
            ) : activeTab?.kind === 'evidence' ? (
              <EvidenceView examples={examples} />
            ) : activeTab?.kind === 'rollout-tree' ? (
              <RolloutTree rollout={activeRollout} />
            ) : (
              <>
                <TimeGraph3D artifact={artifact} frames={frames} branches={activeRollout?.result?.branches ?? []} timeCursor={store.timeCursor} onSelect={store.selectObject} />
                <Timeline max={maxTime} value={store.timeCursor} onChange={store.setTimeCursor} />
              </>
            )}
          </div>
          {busy && <div className="busy">{busy}...</div>}
        </section>
        <RightSidebar
          active={store.rightTab}
          setActive={store.setRightTab}
          selectedModel={selectedModel}
          examples={examples}
          instances={store.instances}
          selectedObject={store.selectedObject}
          onChat={(message) => selectedModel ? api.chat(selectedModel.id, message) : Promise.resolve({ id: 'no_model', summary: 'Select a model first.', status: 'proposed', operations: [] } satisfies AgentPatch)}
          onApplyPatch={async (patchId) => { await api.applyPatch(patchId); await refresh(selectedModel?.id) }}
          onSchemaChange={async (schema) => { if (!selectedModel) return; await api.saveSchema(selectedModel.id, schema); await refresh(selectedModel.id) }}
          onCreateExample={createExample}
          onTrain={train}
          onRollout={runRollout}
        />
      </main>
      {showHelp && <HelpModal onClose={() => setShowHelp(false)} />}
    </div>
  )
}

type WorkflowStep = {
  id: string
  label: string
  detail: string
  rightTab: RightTab
  mainTab: 'world' | 'canvas' | 'evidence'
  done: (state: { compileStatus?: string; hasExamples: boolean; hasCheckpoint: boolean }) => boolean
}

const workflowSteps: WorkflowStep[] = [
  { id: 'articulate', label: 'Articulate', detail: 'Chat into ontology', rightTab: 'chat', mainTab: 'world', done: () => true },
  { id: 'structure', label: 'Structure', detail: 'Schema and entities', rightTab: 'structure', mainTab: 'canvas', done: ({ compileStatus }) => compileStatus === 'compiled' },
  { id: 'examples', label: 'Examples', detail: 'Sparse dynamics', rightTab: 'examples', mainTab: 'evidence', done: ({ hasExamples }) => hasExamples },
  { id: 'compile', label: 'Compile', detail: 'Canvas artifact', rightTab: 'model', mainTab: 'canvas', done: ({ compileStatus }) => compileStatus === 'compiled' },
  { id: 'train', label: 'Fine Tune', detail: 'Canvas diffusion', rightTab: 'fineTune', mainTab: 'evidence', done: ({ hasCheckpoint }) => hasCheckpoint },
  { id: 'rollouts', label: 'Rollouts', detail: 'Forecast branches', rightTab: 'rollouts', mainTab: 'world', done: () => false },
]

function WorkflowRail({
  activeRightTab,
  compileStatus,
  hasExamples,
  hasCheckpoint,
  onStep,
}: {
  activeRightTab: RightTab
  compileStatus?: string
  hasExamples: boolean
  hasCheckpoint: boolean
  onStep: (step: WorkflowStep) => void
}) {
  const state = { compileStatus, hasExamples, hasCheckpoint }
  return (
    <div className="workflowRail">
      {workflowSteps.map((step, index) => (
        <button
          key={step.id}
          className={`${activeRightTab === step.rightTab ? 'active' : ''} ${step.done(state) ? 'done' : ''}`}
          onClick={() => onStep(step)}
        >
          <span className="stepIndex">{index + 1}</span>
          <span className="stepText"><strong>{step.label}</strong><small>{step.detail}</small></span>
        </button>
      ))}
    </div>
  )
}

async function pollJob<T extends { status: string }>(id: string, getter: (id: string) => Promise<T>): Promise<T> {
  for (let i = 0; i < 240; i++) {
    const job = await getter(id)
    if (job.status === 'completed' || job.status === 'failed') return job
    await new Promise((r) => setTimeout(r, 500))
  }
  return getter(id)
}

function CanvasArtifact({ artifact }: { artifact?: CompiledArtifact }) {
  return (
    <div className="artifactView">
      <h2>Compiled Canvas</h2>
      <p className="muted">Compiler: {artifact?.compiler ?? 'not compiled'}</p>
      <div className="canvasGrid" style={{ gridTemplateColumns: `repeat(${artifact?.layout.width ?? 16}, 1fr)` }}>
        {(artifact?.layout.regions ?? []).map((r) => <div key={r.id} className="canvasCell" title={r.path}>{r.label.slice(0, 8)}</div>)}
      </div>
      <pre>{JSON.stringify(artifact?.diagnostics ?? { status: 'Compile a world model to see canvas metadata.' }, null, 2)}</pre>
    </div>
  )
}

function EvidenceView({ examples }: { examples: DynamicsExample[] }) {
  return <div className="artifactView"><h2>Evidence And Sparse Examples</h2>{examples.map((e) => <pre key={e.id}>{JSON.stringify(e, null, 2)}</pre>)}</div>
}

function RolloutTree({ rollout }: { rollout?: RolloutRun }) {
  return <div className="artifactView"><h2>Top-k Rollout Clusters</h2>{rollout?.result?.branches.map((b) => <div className="branch" key={b.id}><strong>{b.label}</strong><span>{Math.round(b.probability * 100)}%</span><span>score {b.score.toFixed(3)}</span></div>)}</div>
}
