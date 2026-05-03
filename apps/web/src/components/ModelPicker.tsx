import { useEffect, useRef, useState } from 'react'
import type { WorldModelRecord } from '../types'

interface Props {
  models: WorldModelRecord[]
  selectedId?: string
  onSelect: (id: string) => void
}

export function ModelPicker({ models, selectedId, onSelect }: Props) {
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  const selected = models.find((m) => m.id === selectedId)

  useEffect(() => {
    if (!open) return
    function handle(e: MouseEvent) {
      if (!ref.current?.contains(e.target as Node)) setOpen(false)
    }
    function key(e: KeyboardEvent) {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', handle)
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('mousedown', handle)
      document.removeEventListener('keydown', key)
    }
  }, [open])

  return (
    <div ref={ref} className="picker">
      <button
        className="pickerTrigger"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span>{selected?.name ?? 'no models'}</span>
        <span className="pickerCaret" aria-hidden>▾</span>
      </button>
      {open && (
        <ul className="pickerMenu" role="listbox">
          {models.length === 0 && <li className="pickerEmpty">no models</li>}
          {models.map((m) => (
            <li key={m.id}>
              <button
                role="option"
                aria-selected={m.id === selectedId}
                className={`pickerItem ${m.id === selectedId ? 'sel' : ''}`}
                onClick={() => { onSelect(m.id); setOpen(false) }}
              >
                <span className="pickerName">{m.name}</span>
                <span className="pickerStatus">{m.compile_status}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}
