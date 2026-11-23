import { ArrowRight } from 'lucide-react'
import { Link, useLocation } from 'wouter'
import { cx, Tooltip } from '../../ds'
import { describeStep, nextAction, STEPS, stepForPath, STATUS_TEXT, type StepState } from './model'
import { usePipeline } from './api'
import s from './Pipeline.module.css'

/** Header strip: sim, data, train, eval and deploy with a quiet status mark each. Every chip navigates to its section. */
export function PipelineChips() {
  const states = usePipeline()
  const [path] = useLocation()
  const here = stepForPath(path)?.id
  return (
    <nav className={s.chips} aria-label="Pipeline">
      {STEPS.map((def, i) => {
        const state = states.find((x) => x.id === def.id)
        const status = state?.status ?? null
        return (
          <span key={def.id} className={s.cell}>
            {i > 0 && <span className={s.sep} aria-hidden />}
            <Tooltip content={describeStep(def, state)} side="bottom">
              <Link
                href={def.path}
                className={cx(s.chip, here === def.id && s.current)}
                data-testid={`pipe-${def.id}`}
                data-status={def.id === 'sim' ? 'always' : (status ?? 'unknown')}
                aria-label={`${def.label}: ${def.id === 'sim' ? 'always available' : status ? STATUS_TEXT[status] : 'status unavailable'}`}
                aria-current={here === def.id ? 'step' : undefined}
              >
                <Mark status={status} sim={def.id === 'sim'} />
                <span className={s.label}>{def.label}</span>
              </Link>
            </Tooltip>
          </span>
        )
      })}
    </nav>
  )
}

function Mark({ status, sim }: { status: StepState['status']; sim: boolean }) {
  if (status === null) return <span className={cx(s.mark, sim && s.always)} aria-hidden />
  return <span className={cx(s.mark, s[status])} aria-hidden />
}

/** "Next: Train" link for the current section, shown when it is the sensible next move. */
export function NextStepLink() {
  const states = usePipeline()
  const [path] = useLocation()
  const here = stepForPath(path)
  const next = here ? nextAction(here.id, states) : null
  if (!next) return null
  return (
    <Link href={next.step.path} className={s.next} data-testid="pipe-next">
      {next.label}
      <ArrowRight size={13} aria-hidden />
    </Link>
  )
}

/** Plain-words deploy status for the Robot screen's empty state. */
export function DeployStatus() {
  const state = usePipeline().find((x) => x.id === 'deploy')
  const def = STEPS.find((d) => d.id === 'deploy')
  return <span data-testid="deploy-status">{def ? describeStep(def, state) : ''}</span>
}
