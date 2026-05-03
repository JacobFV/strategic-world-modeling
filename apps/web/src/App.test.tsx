import { render, screen } from '@testing-library/react'
import { expect, test, vi } from 'vitest'
import App from './App'

vi.stubGlobal('fetch', vi.fn(async (url: string) => {
  if (url === '/api/world-models') {
    return Response.json([{ id: 'wm_1', name: 'Test World', description: '', active_schema_version_id: 'schema_1', compile_status: 'compiled' }])
  }
  if (url === '/api/world-models/wm_1') {
    return Response.json({
      id: 'wm_1',
      name: 'Test World',
      active_schema_version_id: 'schema_1',
      compile_status: 'compiled',
      active_schema: {
        id: 's',
        name: 'S',
        description: '',
        classes: [],
        entities: [],
        interactions: [],
        projection: { include: [], exclude: [], entity_ids: [], d_model: 32, time_steps: 12 },
      },
      compiled_artifact: { artifact: { schema_hash: 'x', d_model: 32, time_steps: 12, num_positions: 1, layout: { width: 16, height: 1, regions: [] }, field_registry: [], hierarchy: [], topology: [], program: { regions: {} }, diagnostics: {} } },
    })
  }
  if (url === '/api/world-models/wm_1/examples') return Response.json([])
  if (url === '/api/world-instances?world_model_id=wm_1') return Response.json([{ id: 'wi_1', world_model_id: 'wm_1', name: 'Baseline', initial_condition: [], decoded_frames: [], graph_view_state: {} }])
  return Response.json({})
}) as unknown as typeof fetch)

test('renders workbench shell', async () => {
  render(<App />)
  expect(await screen.findByText('swm')).toBeInTheDocument()
  expect(await screen.findAllByText(/compile/i)).not.toHaveLength(0)
  expect(await screen.findByText(/topology/)).toBeInTheDocument()
})
