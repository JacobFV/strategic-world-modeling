import { ModelPicker } from './ModelPicker'
import type { WorldModelRecord } from '../types'

export type StageKey = 'schema' | 'examples' | 'compiled' | 'checkpoint' | 'rollout'

export interface Stage {
  key: StageKey
  label: string
  status: 'todo' | 'doing' | 'done'
  detail?: string
  onClick?: () => void
}

interface Props {
  models: WorldModelRecord[]
  selectedId?: string
  onSelect: (id: string) => void
  onCreate: () => void
  stages: Stage[]
  busy?: string
}

export function TopBar({ models, selectedId, onSelect, onCreate, stages, busy }: Props) {
  return (
    <header className="topBar">
      <div className="brand">swm</div>
      <ModelPicker models={models} selectedId={selectedId} onSelect={onSelect} />
      <button className="newBtn" onClick={onCreate}>new</button>
      <ol className="stageStrip">
        {stages.map((s, i) => (
          <li key={s.key}>
            <button
              className={`stage ${s.status}`}
              onClick={s.onClick}
              disabled={!s.onClick}
              title={s.detail ?? s.label}
            >
              <span className="stageNum">{String(i + 1).padStart(2, '0')}</span>
              <span className="stageLabel">{s.label.toLowerCase()}</span>
              {s.detail && <span className="stageDetail">{s.detail}</span>}
            </button>
          </li>
        ))}
      </ol>
      <div className="busySlot">{busy && <span className="busy">{busy.toLowerCase()}…</span>}</div>
    </header>
  )
}
