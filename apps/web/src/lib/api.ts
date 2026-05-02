import type { AgentPatch, DynamicsExample, Job, RolloutRun, WorldInstance, WorldModelRecord, WorldSchemaSpec } from '../types'

const jsonHeaders = { 'Content-Type': 'application/json' }

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init)
  if (!res.ok) {
    throw new Error(await res.text())
  }
  return (await res.json()) as T
}

export const api = {
  worldModels: () => request<WorldModelRecord[]>('/api/world-models'),
  worldModel: (id: string) => request<WorldModelRecord>(`/api/world-models/${id}`),
  createWorldModel: (name: string) =>
    request<WorldModelRecord>('/api/world-models', {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify({ name, description: 'Generated interactively' }),
    }),
  saveSchema: (modelId: string, schema: WorldSchemaSpec) =>
    request<{ id: string; version: number; schema: WorldSchemaSpec }>(`/api/world-models/${modelId}/schema-versions`, {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify(schema),
    }),
  compile: (modelId: string) => request(`/api/world-models/${modelId}/compile`, { method: 'POST' }),
  examples: (modelId: string) => request<DynamicsExample[]>(`/api/world-models/${modelId}/examples`),
  createExample: (modelId: string, body: Omit<DynamicsExample, 'id' | 'world_model_id'>) =>
    request<DynamicsExample>(`/api/world-models/${modelId}/examples`, {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify(body),
    }),
  instances: (modelId: string) => request<WorldInstance[]>(`/api/world-instances?world_model_id=${modelId}`),
  createInstance: (world_model_id: string, name: string, initial_condition: WorldInstance['initial_condition']) =>
    request<WorldInstance>('/api/world-instances', {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify({ world_model_id, name, initial_condition }),
    }),
  train: (world_model_id: string, example_ids: string[]) =>
    request<Job>('/api/training-jobs', {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify({ world_model_id, example_ids, epochs: 8, diffusion_steps: 40 }),
    }),
  trainingJob: (id: string) => request<Job>(`/api/training-jobs/${id}`),
  rollout: (world_model_id: string, source_instance_id: string) =>
    request<RolloutRun>('/api/rollout-runs', {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify({ world_model_id, source_instance_id, horizon: 12, sample_count: 24, top_k: 5 }),
    }),
  rolloutRun: (id: string) => request<RolloutRun>(`/api/rollout-runs/${id}`),
  chat: (world_model_id: string, message: string) =>
    request<AgentPatch>('/api/agent/chat', {
      method: 'POST',
      headers: jsonHeaders,
      body: JSON.stringify({ world_model_id, message }),
    }),
  applyPatch: (patchId: string) => request(`/api/agent/patches/${patchId}/apply`, { method: 'POST' }),
}
