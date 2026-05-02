import { X } from 'lucide-react'

export function HelpModal({ onClose }: { onClose: () => void }) {
  return (
    <div className="modalScrim" role="dialog" aria-modal="true" aria-labelledby="help-title">
      <div className="helpModal">
        <div className="modalHeader">
          <h2 id="help-title">Modeling Workflow</h2>
          <button className="iconButton" title="Close" onClick={onClose}><X size={16} /></button>
        </div>
        <div className="guideList">
          <GuideStep n="1" title="Articulate" text="Describe the strategic system in chat: actors, resources, incentives, frictions, and target outcomes." />
          <GuideStep n="2" title="Structure" text="Turn the conversation into schema fields, entity instances, and causal interactions." />
          <GuideStep n="3" title="Bind Evidence" text="Add sparse examples. Only observed slices need values; the trainer masks unknown fields." />
          <GuideStep n="4" title="Compile" text="Compile the dynamic ontology into canvas regions, topology, field registry, and layout." />
          <GuideStep n="5" title="Fine Tune" text="Train the canvas diffusion world model against the bound dynamics examples." />
          <GuideStep n="6" title="Roll Out" text="Run forecast branches, scrub the timeline, inspect gradients, tendencies, and counterfactual trails." />
        </div>
      </div>
    </div>
  )
}

function GuideStep({ n, title, text }: { n: string; title: string; text: string }) {
  return (
    <div className="guideStep">
      <span>{n}</span>
      <div>
        <strong>{title}</strong>
        <p>{text}</p>
      </div>
    </div>
  )
}
