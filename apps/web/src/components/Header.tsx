import { Boxes, BrainCircuit, CircleHelp, GitBranch, Play } from 'lucide-react'
import type { WorldModelRecord } from '../types'

export function Header({
  models,
  selectedId,
  onSelect,
  onCreate,
  onCompile,
  onHelp,
}: {
  models: WorldModelRecord[]
  selectedId?: string
  onSelect: (id: string) => void
  onCreate: () => void
  onCompile: () => void
  onHelp: () => void
}) {
  const selected = models.find((m) => m.id === selectedId)
  return (
    <header className="appHeader">
      <div className="brand"><BrainCircuit size={18} /> Strategic World Modeling</div>
      <select value={selectedId ?? ''} onChange={(e) => onSelect(e.currentTarget.value)}>
        {models.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
      </select>
      <div className="statusPill"><Boxes size={14} /> {selected?.compile_status ?? 'uncompiled'}</div>
      <div className="statusPill"><GitBranch size={14} /> {selected?.current_checkpoint_id ? 'checkpoint' : 'no checkpoint'}</div>
      <button onClick={onCompile}><Play size={14} /> Compile</button>
      <button onClick={onCreate}>New model</button>
      <button className="iconButton" title="Workflow guide" onClick={onHelp}><CircleHelp size={16} /></button>
    </header>
  )
}
