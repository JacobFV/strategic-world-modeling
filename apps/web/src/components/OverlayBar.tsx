import type { Overlay } from '../lib/store'

const items: Array<{ key: Overlay; label: string; tip: string }> = [
  { key: 'topology', label: 'topology', tip: 'compiled topology edges' },
  { key: 'tendencies', label: 'tendencies', tip: 'local drift vectors per field' },
  { key: 'gradients', label: 'gradients', tip: 'entity-to-entity sensitivity' },
  { key: 'branches', label: 'branches', tip: 'top-k rollout cluster trails' },
  { key: 'coverage', label: 'coverage', tip: 'observed vs decoded sparsity' },
]

export function OverlayBar({ overlays, onToggle }: { overlays: Record<Overlay, boolean>; onToggle: (key: Overlay) => void }) {
  return (
    <div className="overlayBar">
      <span className="barLabel">overlays</span>
      {items.map(({ key, label, tip }) => (
        <button
          key={key}
          className={`overlayItem ${overlays[key] ? 'on' : 'off'}`}
          onClick={() => onToggle(key)}
          title={tip}
        >
          {label}
        </button>
      ))}
    </div>
  )
}
