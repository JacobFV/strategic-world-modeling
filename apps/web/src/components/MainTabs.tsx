import { Activity, BarChart3, Database, GitFork, Network } from 'lucide-react'
import type { MainTab } from '../lib/store'

const icons = {
  world: Activity,
  'rollout-tree': GitFork,
  canvas: Network,
  evidence: Database,
  eval: BarChart3,
}

export function MainTabs({ tabs, activeId, onActive }: { tabs: MainTab[]; activeId?: string; onActive: (id: string) => void }) {
  return (
    <div className="mainTabs">
      {tabs.map((tab) => {
        const Icon = icons[tab.kind]
        return (
          <button key={tab.id} className={tab.id === activeId ? 'active' : ''} onClick={() => onActive(tab.id)}>
            <Icon size={14} /> {tab.label}
          </button>
        )
      })}
    </div>
  )
}

