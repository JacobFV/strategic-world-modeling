import { useCallback, useEffect, useRef, useState } from 'react'
import type { TimelineMarker } from '../lib/store'

interface Props {
  max: number
  value: number
  observedAt?: boolean[]
  markers: TimelineMarker[]
  onChange: (v: number) => void
  onToggleMarker: (t: number) => void
}

export function Timeline({ max, value, observedAt, markers, onChange, onToggleMarker }: Props) {
  const [playing, setPlaying] = useState(false)
  const playRef = useRef<number | null>(null)
  const trackRef = useRef<HTMLDivElement>(null)
  const last = Math.max(0, max - 1)

  useEffect(() => {
    if (!playing) return
    let v = value
    playRef.current = window.setInterval(() => {
      v = v >= last ? 0 : v + 1
      onChange(v)
    }, 240)
    return () => { if (playRef.current) window.clearInterval(playRef.current) }
  }, [playing, last])

  const frameAt = useCallback((clientX: number) => {
    const el = trackRef.current
    if (!el) return value
    const rect = el.getBoundingClientRect()
    const ratio = (clientX - rect.left) / rect.width
    return Math.max(0, Math.min(last, Math.round(ratio * last)))
  }, [last, value])

  const beginScrub = (e: React.PointerEvent) => {
    e.preventDefault()
    ;(e.target as Element).setPointerCapture?.(e.pointerId)
    onChange(frameAt(e.clientX))
    const move = (ev: PointerEvent) => onChange(frameAt(ev.clientX))
    const up = () => {
      window.removeEventListener('pointermove', move)
      window.removeEventListener('pointerup', up)
    }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
  }

  const tickStep = last >= 50 ? 10 : last >= 20 ? 5 : 1
  const ticks = Array.from({ length: last + 1 }, (_, t) => t)
  const pct = (t: number) => `${(t / Math.max(1, last)) * 100}%`

  return (
    <div className="timeline">
      <div className="tlControls">
        <button className="tlBtn" onClick={() => onChange(0)} title="start">⟨⟨</button>
        <button className="tlBtn" onClick={() => onChange(Math.max(0, value - 1))} title="back">⟨</button>
        <button className="tlBtn primary" onClick={() => setPlaying((p) => !p)} title="play/pause">
          {playing ? '❚❚' : '▶'}
        </button>
        <button className="tlBtn" onClick={() => onChange(Math.min(last, value + 1))} title="forward">⟩</button>
        <button className="tlBtn" onClick={() => onChange(last)} title="end">⟩⟩</button>
        <span className="tlFrame">f{String(value).padStart(3, '0')} / {String(last).padStart(3, '0')}</span>
      </div>

      <div className="tlBody" ref={trackRef}>
        <div className="tlRuler" onPointerDown={beginScrub}>
          {ticks.map((t) => {
            const major = t % tickStep === 0
            return (
              <span
                key={t}
                className={`tlTick ${major ? 'major' : ''}`}
                style={{ left: pct(t) }}
              >
                {major && <span className="tlTickLabel">{t}</span>}
              </span>
            )
          })}
        </div>

        <div
          className="tlMarkerLane"
          onPointerDown={(e) => {
            e.preventDefault()
            onToggleMarker(frameAt(e.clientX))
          }}
          title="click to drop / remove a marker"
        >
          {markers.map((m) => (
            <button
              key={m.t}
              className="tlMarker"
              style={{ left: pct(m.t) }}
              onPointerDown={(e) => {
                e.stopPropagation()
                if (e.altKey) onToggleMarker(m.t)
                else onChange(m.t)
              }}
              title={`marker @ f${m.t} (alt-click to remove)`}
            />
          ))}
        </div>

        <div className="tlScrub" onPointerDown={beginScrub}>
          {observedAt?.map((o, t) =>
            o ? <span key={t} className="tlObs" style={{ left: pct(t) }} /> : null,
          )}
          <span className="tlPlayhead" style={{ left: pct(value) }}>
            <span className="tlPlayheadHandle" />
          </span>
        </div>
      </div>
    </div>
  )
}
