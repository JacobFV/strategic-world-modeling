import { useState } from 'react'
import type { AgentPatch } from '../types'
import type { Selection } from '../lib/store'

interface Props {
  patches: AgentPatch[]
  selection?: Selection
  hasModel: boolean
  onChat: (message: string) => Promise<AgentPatch>
  onApplyPatch: (patchId: string) => Promise<void>
  onPushPatch: (patch: AgentPatch) => void
}

export function ChatDock({ patches, selection, hasModel, onChat, onApplyPatch, onPushPatch }: Props) {
  const [message, setMessage] = useState('')
  const [pending, setPending] = useState(false)
  const placeholder = selection
    ? `re: ${selection.label}…`
    : 'describe a dynamic, propose entities, or ask for an explanation'

  async function send() {
    const text = message.trim()
    if (!text || !hasModel) return
    setPending(true)
    try {
      const ctx = selection ? `[ctx: ${selection.kind} ${selection.label} (${selection.id})] ` : ''
      const patch = await onChat(ctx + text)
      onPushPatch(patch)
      setMessage('')
    } finally {
      setPending(false)
    }
  }

  return (
    <div className="chatDock">
      <div className="paneHead">
        <span className="paneTitle">chat</span>
      </div>
      <div className="chatLog">
        {patches.length === 0 && (
          <p className="hint">
            chat is the universal command. describe an actor, a friction, an outcome — proposals appear as patches you can apply.
          </p>
        )}
        {patches.map((patch) => (
          <article className="patch" key={patch.id}>
            <header>
              <strong>{patch.summary}</strong>
              <span>{patch.provider ?? 'agent'}{patch.model ? ` · ${patch.model}` : ''}</span>
            </header>
            {patch.operations.map((op, i) => (
              <div className="op" key={i}>
                <span className="opTag">{op.op.replace('_', ' ')}</span>
                <span className="opTarget">{op.target}</span>
                {op.rationale && <p>{op.rationale}</p>}
              </div>
            ))}
            {patch.operations.length > 0 && (
              <button className="applyBtn" onClick={() => onApplyPatch(patch.id)}>apply</button>
            )}
            {patch.provider_error && <pre>{patch.provider_error}</pre>}
          </article>
        ))}
      </div>
      <div className="chatInput">
        <textarea
          value={message}
          onChange={(e) => setMessage(e.currentTarget.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
              e.preventDefault()
              void send()
            }
          }}
          placeholder={placeholder}
          rows={2}
        />
        <button onClick={() => void send()} disabled={pending || !hasModel || !message.trim()}>
          {pending ? '…' : 'send'}
        </button>
      </div>
    </div>
  )
}
