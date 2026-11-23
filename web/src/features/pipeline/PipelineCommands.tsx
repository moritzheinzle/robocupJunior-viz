import { ArrowRight, Workflow } from 'lucide-react'
import { useEffect } from 'react'
import { navigate } from 'wouter/use-browser-location'
import { registerCommands } from '../../lib/commands'
import { usePipeline } from './api'
import { nextAction, STATUS_TEXT, STEPS, stepForPath } from './model'

/** Palette commands (group "Pipeline"), mounted once in the shell. Titles carry the live status. */
export function PipelineCommands(): null {
  const states = usePipeline()
  const key = states.map((s) => s.status).join()
  useEffect(() => {
    const status = (id: string) => states.find((s) => s.id === id)?.status
    return registerCommands([
      ...STEPS.map((def) => {
        const st = status(def.id)
        return { id: `pipeline.go.${def.id}`, title: `Pipeline: ${def.label}${st ? ` (${STATUS_TEXT[st]})` : ''}`, group: 'Pipeline', icon: <Workflow />, keywords: ['pipeline', 'step', def.id], run: () => navigate(def.path) }
      }),
      {
        id: 'pipeline.next',
        title: 'Pipeline: go to next step',
        group: 'Pipeline',
        icon: <ArrowRight />,
        keywords: ['pipeline', 'next', 'guide'],
        when: () => {
          const here = stepForPath(location.pathname)
          return !!here && nextAction(here.id, states) !== null
        },
        run: () => {
          const here = stepForPath(location.pathname)
          const next = here && nextAction(here.id, states)
          if (next) navigate(next.step.path)
        },
      },
    ])
    // states is derived from key
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return null
}
