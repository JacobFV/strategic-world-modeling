import { useMemo } from 'react'
import type { Selection } from '../lib/store'
import type {
  CompiledArtifact,
  DynamicsExample,
  RolloutRun,
  SparseFieldFrame,
  WorldInstance,
  WorldModelRecord,
  WorldSchemaSpec,
} from '../types'

export interface InspectorProps {
  model?: WorldModelRecord
  artifact?: CompiledArtifact
  selection?: Selection
  instance?: WorldInstance
  rollout?: RolloutRun
  examples: DynamicsExample[]
  timeCursor: number
  onCreateExample: () => void
  onSchemaChange: (schema: WorldSchemaSpec) => void
  onTrain: () => void
  onRollout: (instanceId: string) => void
  onCompile: () => void
  onSelect: (sel?: Selection) => void
}

export function Inspector(props: InspectorProps) {
  const { selection, model, onSelect } = props
  const title = selection ? labelFor(selection.kind) : 'overview'
  const sub = selection?.label ?? model?.name ?? 'no model'
  return (
    <div className="inspector">
      <div className="paneHead">
        <span className="paneTitle">{title}</span>
        <span className="paneSub">{sub}</span>
        {selection && <button className="linkBtn" onClick={() => onSelect(undefined)}>clear</button>}
      </div>
      <div className="inspectorBody">{renderBody(props)}</div>
    </div>
  )
}

function renderBody(props: InspectorProps) {
  const sel = props.selection
  if (!sel) return <OverviewView {...props} />
  switch (sel.kind) {
    case 'field':
      return <FieldView selection={sel} artifact={props.artifact} instance={props.instance} rollout={props.rollout} timeCursor={props.timeCursor} />
    case 'entity':
      return <EntityView selection={sel} artifact={props.artifact} onSelect={props.onSelect} />
    case 'edge':
      return <EdgeView selection={sel} />
    case 'branch':
      return <BranchView selection={sel} rollout={props.rollout} />
    case 'example':
      return <ExampleView selection={sel} examples={props.examples} />
    case 'class':
      return <ClassView selection={sel} model={props.model} onSchemaChange={props.onSchemaChange} />
  }
}

function labelFor(kind: Selection['kind']): string {
  return kind
}

function OverviewView({
  model,
  artifact,
  instance,
  rollout,
  examples,
  onCreateExample,
  onTrain,
  onRollout,
  onCompile,
  onSelect,
}: InspectorProps) {
  const fields = artifact?.field_registry ?? []
  const entities = useMemo(() => {
    const m = new Map<string, { id: string; label: string; count: number }>()
    fields.forEach((f) => {
      const e = m.get(f.entity_id) ?? { id: f.entity_id, label: f.entity_label, count: 0 }
      e.count += 1
      m.set(f.entity_id, e)
    })
    return Array.from(m.values())
  }, [fields])

  return (
    <div className="stack">
      <Section title="model">
        {!model && <p className="muted">pick or create a model in the top bar.</p>}
        {model && (
          <dl className="kv">
            <dt>schema</dt><dd>{model.active_schema_version_id}</dd>
            <dt>compile</dt><dd>{model.compile_status}</dd>
            <dt>checkpoint</dt><dd>{model.current_checkpoint_id ?? '—'}</dd>
            <dt>d_model</dt><dd>{artifact?.d_model ?? '—'}</dd>
            <dt>positions</dt><dd>{artifact?.num_positions ?? '—'}</dd>
            <dt>horizon</dt><dd>{artifact?.time_steps ?? '—'}</dd>
          </dl>
        )}
      </Section>

      <Section title="entities" count={entities.length}>
        {entities.length === 0 ? (
          <p className="muted">no compiled entities.</p>
        ) : (
          <ul className="rows">
            {entities.map((e) => (
              <li key={e.id}>
                <button className="row" onClick={() => onSelect({ kind: 'entity', id: e.id, label: e.label })}>
                  <span>{e.label}</span>
                  <span className="dim">{e.count}</span>
                </button>
              </li>
            ))}
          </ul>
        )}
      </Section>

      <Section title="examples" count={examples.length}>
        {examples.length > 0 && (
          <ul className="rows">
            {examples.map((ex) => (
              <li key={ex.id}>
                <button className="row" onClick={() => onSelect({ kind: 'example', id: ex.id, label: ex.title })}>
                  <span>{ex.title}</span>
                  <span className="dim">{ex.observed_frames.length}f</span>
                </button>
              </li>
            ))}
          </ul>
        )}
        <div className="linkRow">
          <button className="linkBtn" onClick={onCreateExample}>+ sparse</button>
          <button className="linkBtn" onClick={onCompile}>compile</button>
          <button className="linkBtn" onClick={onTrain} disabled={examples.length === 0}>fine tune</button>
          <button className="linkBtn" onClick={() => instance && onRollout(instance.id)} disabled={!instance}>rollout</button>
        </div>
      </Section>

      {rollout?.result && (
        <Section title="last rollout" count={rollout.result.branches.length}>
          <ul className="rows">
            {rollout.result.branches.map((b) => (
              <li key={b.id}>
                <button className="row" onClick={() => onSelect({ kind: 'branch', id: b.id, label: b.label, data: b })}>
                  <span>{b.label}</span>
                  <span className="dim">{Math.round(b.probability * 100)}%</span>
                </button>
              </li>
            ))}
          </ul>
        </Section>
      )}
    </div>
  )
}

function FieldView({
  selection,
  artifact,
  instance,
  rollout,
  timeCursor,
}: {
  selection: Extract<Selection, { kind: 'field' }>
  artifact?: CompiledArtifact
  instance?: WorldInstance
  rollout?: RolloutRun
  timeCursor: number
}) {
  const meta = artifact?.field_registry.find((f) => f.path === selection.id)
  const frames: SparseFieldFrame[] = rollout?.result?.frames ?? instance?.decoded_frames ?? []
  const series = frames.map((f, t) => {
    const hit = f.values.find((x) => x.field_path === selection.id)
    return { t, v: Number(hit?.value ?? 0), obs: Boolean(hit) }
  })
  const tendency = rollout?.result?.tendencies?.find((x) => x.field_path === selection.id)
  return (
    <div className="stack">
      {meta && (
        <Section title={meta.label}>
          <dl className="kv">
            <dt>path</dt><dd className="mono">{meta.path}</dd>
            <dt>family</dt><dd>{meta.family}</dd>
            <dt>carrier</dt><dd>{meta.carrier}</dd>
            <dt>observability</dt><dd>{meta.observability}</dd>
            <dt>kind</dt><dd>{meta.kind}</dd>
            <dt>period</dt><dd>{meta.period}</dd>
            <dt>positions</dt><dd>{meta.positions}</dd>
            <dt>loss weight</dt><dd>{meta.loss_weight}</dd>
          </dl>
        </Section>
      )}
      <Section title="trajectory">
        <Sparkline series={series} cursor={timeCursor} />
        {tendency && <p className="muted">drift {tendency.drift.toFixed(3)} · uncertainty {tendency.uncertainty.toFixed(3)}</p>}
      </Section>
    </div>
  )
}

function EntityView({
  selection,
  artifact,
  onSelect,
}: {
  selection: Extract<Selection, { kind: 'entity' }>
  artifact?: CompiledArtifact
  onSelect: (sel?: Selection) => void
}) {
  const fields = (artifact?.field_registry ?? []).filter((f) => f.entity_id === selection.id)
  return (
    <div className="stack">
      <Section title={selection.label}>
        <dl className="kv">
          <dt>id</dt><dd className="mono">{selection.id}</dd>
          <dt>fields</dt><dd>{fields.length}</dd>
        </dl>
      </Section>
      <Section title="fields" count={fields.length}>
        <ul className="rows">
          {fields.map((f) => (
            <li key={f.path}>
              <button className="row" onClick={() => onSelect({ kind: 'field', id: f.path, label: f.label })}>
                <span>{f.label}</span>
                <span className="dim">{f.family}/{f.carrier}</span>
              </button>
            </li>
          ))}
        </ul>
      </Section>
    </div>
  )
}

function EdgeView({ selection }: { selection: Extract<Selection, { kind: 'edge' }> }) {
  const e = selection.data
  return (
    <div className="stack">
      <Section title={selection.label}>
        <dl className="kv">
          <dt>from</dt><dd>{e?.source.label ?? '—'}</dd>
          <dt>to</dt><dd>{e?.target.label ?? '—'}</dd>
          <dt>kind</dt><dd>{e?.kind ?? '—'}</dd>
          <dt>sign</dt><dd>{e?.sign ?? '—'}</dd>
          <dt>strength</dt><dd>{e ? e.strength.toFixed(3) : '—'}</dd>
        </dl>
      </Section>
    </div>
  )
}

function BranchView({ selection, rollout }: { selection: Extract<Selection, { kind: 'branch' }>; rollout?: RolloutRun }) {
  const branch = rollout?.result?.branches.find((b) => b.id === selection.id) ?? selection.data
  if (!branch) return <p className="muted">no data.</p>
  return (
    <div className="stack">
      <Section title={branch.label}>
        <dl className="kv">
          <dt>probability</dt><dd>{Math.round(branch.probability * 100)}%</dd>
          <dt>score</dt><dd>{branch.score.toFixed(3)}</dd>
          <dt>frames</dt><dd>{branch.representative_frames.length}</dd>
        </dl>
      </Section>
    </div>
  )
}

function ExampleView({
  selection,
  examples,
}: {
  selection: Extract<Selection, { kind: 'example' }>
  examples: DynamicsExample[]
}) {
  const ex = examples.find((e) => e.id === selection.id)
  if (!ex) return null
  const fieldsTouched = new Set(ex.observed_frames.flatMap((f) => f.values.map((v) => v.field_path))).size
  return (
    <div className="stack">
      <Section title={ex.title}>
        <p className="muted">{ex.context}</p>
        <dl className="kv">
          <dt>frames</dt><dd>{ex.observed_frames.length}</dd>
          <dt>fields touched</dt><dd>{fieldsTouched}</dd>
        </dl>
      </Section>
      <Section title="bindings">
        <ul className="rows">
          {ex.observed_frames.map((fr, i) => (
            <li key={i}>
              <div className="row static">
                <span>t{fr.t}</span>
                <span className="dim mono">{fr.values.map((v) => v.field_path).join(', ')}</span>
              </div>
            </li>
          ))}
        </ul>
      </Section>
    </div>
  )
}

function ClassView({
  selection,
  model,
  onSchemaChange,
}: {
  selection: Extract<Selection, { kind: 'class' }>
  model?: WorldModelRecord
  onSchemaChange: (schema: WorldSchemaSpec) => void
}) {
  const schema = model?.active_schema
  const cls = schema?.classes.find((c) => c.id === selection.id)
  if (!schema || !cls) return null
  const updateLabel = (label: string) => {
    onSchemaChange({ ...schema, classes: schema.classes.map((c) => (c.id === cls.id ? { ...c, label } : c)) })
  }
  return (
    <div className="stack">
      <Section title="class">
        <label className="kvField">
          <span>label</span>
          <input value={cls.label} onChange={(e) => updateLabel(e.currentTarget.value)} />
        </label>
        <p className="muted">{cls.fields.length} fields · coarse {cls.coarse_shape.join('×')}</p>
      </Section>
    </div>
  )
}

function Section({ title, count, children }: { title: string; count?: number; children: React.ReactNode }) {
  return (
    <section className="sec">
      <header className="secHead">
        <span className="secTitle">{title}</span>
        {count !== undefined && <span className="secCount">{count}</span>}
      </header>
      <div className="secBody">{children}</div>
    </section>
  )
}

function Sparkline({ series, cursor }: { series: { t: number; v: number; obs: boolean }[]; cursor: number }) {
  if (series.length === 0) return <p className="muted">no data</p>
  const w = 280
  const h = 56
  const min = Math.min(...series.map((s) => s.v), 0)
  const max = Math.max(...series.map((s) => s.v), 1e-6)
  const span = max - min || 1
  const x = (t: number) => (series.length <= 1 ? 0 : (t / (series.length - 1)) * (w - 4) + 2)
  const y = (v: number) => h - 4 - ((v - min) / span) * (h - 8)
  const path = series.map((s, i) => `${i === 0 ? 'M' : 'L'}${x(s.t).toFixed(1)},${y(s.v).toFixed(1)}`).join(' ')
  return (
    <svg className="sparkline" viewBox={`0 0 ${w} ${h}`} width="100%" height={h}>
      <path d={path} fill="none" stroke="currentColor" strokeWidth={1} />
      {series.map((s, i) => (
        s.obs && <circle key={i} cx={x(s.t)} cy={y(s.v)} r={2} fill="currentColor" />
      ))}
      <line x1={x(cursor)} x2={x(cursor)} y1={0} y2={h} stroke="var(--accent)" strokeWidth={1} />
    </svg>
  )
}
