export function Timeline({ max, value, onChange }: { max: number; value: number; onChange: (v: number) => void }) {
  return (
    <div className="timeline">
      <span className="timelineLabel">t0</span>
      <input
        aria-label="timeline"
        type="range"
        min={0}
        max={Math.max(0, max - 1)}
        value={Math.min(value, Math.max(0, max - 1))}
        onChange={(e) => onChange(Number(e.currentTarget.value))}
      />
      <span className="timelineLabel">t{Math.max(0, max - 1)}</span>
    </div>
  )
}

