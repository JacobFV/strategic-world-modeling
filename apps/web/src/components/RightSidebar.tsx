import { Bot, Boxes, Database, GitFork, Info, MessageSquare, Network, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import type { RightTab } from '../lib/store'
import type { AgentPatch, DynamicsExample, WorldInstance, WorldModelRecord, WorldSchemaSpec } from '../types'

const tabs: Array<{ id: RightTab; label: string; icon: typeof Bot }> = [
  { id: 'chat', label: 'Chat', icon: MessageSquare },
  { id: 'model', label: 'Model', icon: Boxes },
  { id: 'structure', label: 'Structure', icon: Network },
  { id: 'examples', label: 'Examples', icon: Database },
  { id: 'fineTune', label: 'Fine Tune', icon: SlidersHorizontal },
  { id: 'rollouts', label: 'Rollouts', icon: GitFork },
  { id: 'inspector', label: 'Inspector', icon: Info },
]

export function RightSidebar(props: {
  active: RightTab
  setActive: (tab: RightTab) => void
  selectedModel?: WorldModelRecord
  examples: DynamicsExample[]
  instances: WorldInstance[]
  selectedObject?: unknown
  onChat: (message: string) => Promise<AgentPatch>
  onApplyPatch: (patchId: string) => Promise<void>
  onSchemaChange: (schema: WorldSchemaSpec) => Promise<void>
  onCreateExample: () => Promise<void>
  onTrain: () => Promise<void>
  onRollout: (instanceId: string) => Promise<void>
}) {
  return (
    <aside className="rightSidebar">
      <div className="sideTabStrip">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button key={id} className={props.active === id ? 'active' : ''} title={label} onClick={() => props.setActive(id)}>
            <Icon size={16} />
          </button>
        ))}
      </div>
      <div className="sidePanel">
        {props.active === 'chat' && <ChatPanel onChat={props.onChat} onApplyPatch={props.onApplyPatch} />}
        {props.active === 'model' && <ModelPanel model={props.selectedModel} />}
        {props.active === 'structure' && props.selectedModel?.active_schema && (
          <StructurePanel schema={props.selectedModel.active_schema} onChange={props.onSchemaChange} />
        )}
        {props.active === 'examples' && <ExamplesPanel examples={props.examples} onCreate={props.onCreateExample} />}
        {props.active === 'fineTune' && <FineTunePanel examples={props.examples} onTrain={props.onTrain} />}
        {props.active === 'rollouts' && <RolloutsPanel instances={props.instances} onRollout={props.onRollout} />}
        {props.active === 'inspector' && <InspectorPanel selected={props.selectedObject} />}
      </div>
    </aside>
  )
}

function ChatPanel({ onChat, onApplyPatch }: { onChat: (message: string) => Promise<AgentPatch>; onApplyPatch: (patchId: string) => Promise<void> }) {
  const [message, setMessage] = useState('Add entity Market Maker and field liquidity pressure, then prepare examples for training.')
  const [patches, setPatches] = useState<AgentPatch[]>([])
  return (
    <section>
      <h2>Chat</h2>
      <textarea value={message} onChange={(e) => setMessage(e.currentTarget.value)} />
      <button
        onClick={async () => {
          const res = await onChat(message)
          setPatches((items) => [res, ...items])
        }}
      >
        Ask agent
      </button>
      <div className="log">
        {patches.map((patch) => (
          <div className="patchCard" key={patch.id}>
            <div className="patchMeta">
              <strong>{patch.summary}</strong>
              <span>{patch.provider ?? 'agent'}{patch.model ? ` / ${patch.model}` : ''}</span>
            </div>
            {patch.operations.map((op, index) => (
              <div className="opRow" key={`${patch.id}:${index}`}>
                <span>{op.op}</span>
                <strong>{op.target}</strong>
                <p>{op.rationale}</p>
              </div>
            ))}
            <button onClick={() => onApplyPatch(patch.id)}>Apply patch</button>
            {patch.provider_error && <pre>{patch.provider_error}</pre>}
          </div>
        ))}
      </div>
    </section>
  )
}

function ModelPanel({ model }: { model?: WorldModelRecord }) {
  return (
    <section>
      <h2>Model</h2>
      <dl className="kv">
        <dt>Name</dt><dd>{model?.name}</dd>
        <dt>Schema</dt><dd>{model?.active_schema_version_id}</dd>
        <dt>Compile</dt><dd>{model?.compile_status}</dd>
        <dt>Checkpoint</dt><dd>{model?.current_checkpoint_id ?? 'none'}</dd>
      </dl>
    </section>
  )
}

function StructurePanel({ schema, onChange }: { schema: WorldSchemaSpec; onChange: (schema: WorldSchemaSpec) => Promise<void> }) {
  const [draft, setDraft] = useState(schema)
  const addField = () => {
    const cls = draft.classes[0]
    if (!cls) return
    const id = `field_${cls.fields.length + 1}`
    setDraft({
      ...draft,
      classes: draft.classes.map((c, i) =>
        i === 0
          ? {
              ...c,
              fields: [
                ...c.fields,
                { id, label: `Field ${cls.fields.length + 1}`, kind: 'scalar', period: 1, family: 'state', carrier: 'diffusive', loss_weight: 1, is_output: true, semantic_type: id, observability: 'latent', shape: [1, 1] },
              ],
            }
          : c,
      ),
    })
  }
  const addEntity = () => {
    const cls = draft.classes[0]
    if (!cls) return
    const id = `entity_${draft.entities.length + 1}`
    setDraft({ ...draft, entities: [...draft.entities, { id, label: `Entity ${draft.entities.length + 1}`, class_id: cls.id, description: '', tags: [], fidelity: 'standard' }], projection: { ...draft.projection, entity_ids: [...draft.projection.entity_ids, id] } })
  }
  return (
    <section>
      <h2>Structure</h2>
      <div className="buttonRow"><button onClick={addField}>Add field</button><button onClick={addEntity}>Add entity</button><button onClick={() => onChange(draft)}>Save schema</button></div>
      <h3>Classes</h3>
      {draft.classes.map((c) => (
        <div className="listItem" key={c.id}>
          <strong>{c.label}</strong>
          <span>{c.fields.length} fields</span>
        </div>
      ))}
      <h3>Entities</h3>
      {draft.entities.map((e) => (
        <div className="listItem" key={e.id}><strong>{e.label}</strong><span>{e.class_id}</span></div>
      ))}
    </section>
  )
}

function ExamplesPanel({ examples, onCreate }: { examples: DynamicsExample[]; onCreate: () => Promise<void> }) {
  return (
    <section>
      <h2>Examples</h2>
      <button onClick={onCreate}>Add sparse example</button>
      {examples.map((ex) => <div className="listItem" key={ex.id}><strong>{ex.title}</strong><span>{ex.observed_frames.length} frames</span></div>)}
    </section>
  )
}

function FineTunePanel({ examples, onTrain }: { examples: DynamicsExample[]; onTrain: () => Promise<void> }) {
  return (
    <section>
      <h2>Fine Tune</h2>
      <p>{examples.length} sparse examples ready for masked canvas diffusion. Training is disabled until at least one example is bound.</p>
      <button onClick={onTrain}>Start PyTorch job</button>
    </section>
  )
}

function RolloutsPanel({ instances, onRollout }: { instances: WorldInstance[]; onRollout: (instanceId: string) => Promise<void> }) {
  return (
    <section>
      <h2>Rollouts</h2>
      {instances.map((inst) => <div className="listItem" key={inst.id}><strong>{inst.name}</strong><button onClick={() => onRollout(inst.id)}>Run from checkpoint</button></div>)}
    </section>
  )
}

function InspectorPanel({ selected }: { selected?: unknown }) {
  return (
    <section>
      <h2>Inspector</h2>
      <pre>{JSON.stringify(selected ?? { note: 'Select a node, edge, trail, branch, or statistic.' }, null, 2)}</pre>
    </section>
  )
}
