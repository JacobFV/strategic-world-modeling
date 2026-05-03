export async function pollJob<T extends { status: string }>(
  id: string,
  getter: (id: string) => Promise<T>,
  { intervalMs = 500, maxIters = 240 }: { intervalMs?: number; maxIters?: number } = {},
): Promise<T> {
  for (let i = 0; i < maxIters; i++) {
    const job = await getter(id)
    if (job.status === 'completed' || job.status === 'failed') return job
    await new Promise((r) => setTimeout(r, intervalMs))
  }
  return getter(id)
}
