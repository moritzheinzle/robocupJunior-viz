import { useMutation } from '@tanstack/react-query'
import { toast } from '../../ds'
import { api } from '../client'

export function useCancelJob() {
  return useMutation({
    mutationFn: async (id: string) => {
      const { error } = await api.POST('/api/jobs/{job_id}/cancel', { params: { path: { job_id: id } } })
      if (error) throw new Error('cancel failed')
    },
    onError: (e) => toast.error(e.message),
  })
}

/** `--dev` servers only: start a demo job (default: a child-process job). */
export async function startDemoJob(kind: 'gl' | 'thread' | 'process' = 'process'): Promise<void> {
  // Not in the OpenAPI schema: the route only exists on `--dev` servers.
  const res = await fetch(`/api/dev/jobs/${kind}`, { method: 'POST' })
  if (!res.ok) toast.error('Could not start demo job')
}
