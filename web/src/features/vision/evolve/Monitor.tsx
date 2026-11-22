import { Ban, MoreHorizontal, Pause, Play, Square, Zap } from 'lucide-react'
import { memo, useMemo } from 'react'
import { Badge, Button, Card, IconButton, Menu, Progress, Spinner } from '../../../ds'
import { formatDuration } from '../../../lib/format'
import { Chart } from '../../train/Chart'
import { burst, cancelRun, followJob, stopRun, togglePause } from './follow'
import { curvesOf, isTerminal, progressFraction, scatterPoints, STATE_LABEL, viewState, type EvolveDetail } from './model'
import { Candidates } from './Candidates'
import { Scatter } from './Scatter'
import { useEvolve } from './store'
import s from './Evolve.module.css'

const BADGE: Record<string, 'neutral' | 'outline' | 'danger'> = { failed: 'danger', finished: 'outline', stopped: 'outline', cancelled: 'outline' }

function Controls({ d }: { d: EvolveDetail }) {
  const intent = useEvolve((e) => e.intent)
  const state = viewState(d.state, intent)
  const ended = isTerminal(d.state)
  const stopping = d.state === 'stopping'
  const resumeLabel = state === 'paused' || state === 'resuming'
  return (
    <div className={s.controls} role="toolbar" aria-label="Evolution controls">
      <Button
        size="sm"
        icon={state === 'pausing' || state === 'resuming' ? <Spinner size={12} /> : resumeLabel ? <Play /> : <Pause />}
        disabled={ended || stopping || state === 'starting'}
        onClick={() => void togglePause()}
        title={state === 'pausing' ? 'Waiting for the candidates in flight to finish. Click to cancel the pause.' : undefined}
        data-testid="evolve-pause"
        data-pending={state === 'pausing' || state === 'resuming' || undefined}
      >
        {state === 'pausing' ? 'Pausing…' : state === 'resuming' ? 'Resuming…' : resumeLabel ? 'Resume' : 'Pause'}
      </Button>
      <Button size="sm" icon={<Square />} disabled={ended || stopping} onClick={() => void stopRun()} data-testid="evolve-stop" title="Finish early and keep the partial result">
        Stop
      </Button>
      <IconButton size="sm" label="Mutation burst: x2.5 for 3 generations" keys="U" icon={<Zap />} disabled={ended || stopping || d.state === 'starting'} onClick={() => void burst()} data-testid="evolve-burst" />
      <Menu
        align="end"
        trigger={<IconButton size="sm" label="More controls" icon={<MoreHorizontal />} data-testid="evolve-more" />}
        items={[{ label: 'Hard cancel', icon: <Ban />, danger: true, disabled: ended, onSelect: () => void cancelRun() }]}
      />
    </div>
  )
}

function Status() {
  const d = useEvolve((e) => e.detail)
  const intent = useEvolve((e) => e.intent)
  const jobId = useEvolve((e) => e.jobId)
  const lost = useEvolve((e) => e.lost)
  if (!jobId)
    return (
      <Card className={s.status} data-testid="evolve-empty">
        <span className={s.statusLine}>No evolution yet. Build a benchmark on the left, then start: curves, the Pareto front and candidates appear here live.</span>
      </Card>
    )
  if (lost)
    return (
      <Card className={s.status} data-testid="evolve-lost">
        <span>This evolution is no longer on the server (it was pruned or the server restarted).</span>
        <Button size="sm" onClick={() => followJob(null)}>
          Dismiss
        </Button>
      </Card>
    )
  if (!d)
    return (
      <Card className={s.status}>
        <span className={s.row}>
          <Spinner size={14} /> Loading evolution…
        </span>
      </Card>
    )
  const state = viewState(d.state, intent)
  const ended = isTerminal(d.state)
  const frac = progressFraction(d)
  return (
    <Card className={s.status} data-testid="evolve-status" data-state={state}>
      <div className={s.statusTop}>
        <div className={s.statusText}>
          <Badge variant={BADGE[state] ?? 'neutral'}>{STATE_LABEL[state] ?? state}</Badge>
          {d.partial && <Badge variant="outline">partial</Badge>}
          <span className={s.statusLine} data-testid="evolve-status-text">
            {d.status_text}
          </span>
        </div>
        <Controls d={d} />
      </div>
      <Progress value={ended && d.state === 'finished' ? 1 : frac} label="Evolution progress" />
      <div className={s.statsRow}>
        <span className="tnum" data-testid="evolve-gen">
          gen {d.generation}/{d.max_generations}
        </span>
        {!ended && d.gen_size > 0 && (
          <span className="tnum">
            {d.gen_done}/{d.gen_size} candidates
          </span>
        )}
        <span className="tnum">{d.evals_total} evals</span>
        <span className="tnum">{d.evals_per_sec.toFixed(1)} /s</span>
        <span className="tnum">{formatDuration(d.elapsed_s)}</span>
        <span>{d.backend}</span>
        <span className="tnum">{d.n_samples} samples</span>
      </div>
      {d.partial && (
        <p className={s.banner} data-testid="evolve-partial">
          Partial result: the run ended inside a generation. Champion and Pareto front include the candidates that had finished by then.
        </p>
      )}
      {d.error && (
        <p className={s.errText} role="alert" data-testid="evolve-error">
          {d.error}
        </p>
      )}
    </Card>
  )
}

const Curves = memo(function Curves() {
  const history = useEvolve((e) => e.detail?.history)
  // short runs keep their final x scale; a long one grows with its history instead of squeezing the first points
  const max = useEvolve((e) => (e.detail && e.detail.max_generations <= 60 ? e.detail.max_generations : undefined))
  const curves = useMemo(() => curvesOf(history ?? []), [history])
  return (
    <div className={s.charts}>
      <Card>
        <Chart
          title="Fitness"
          testId="evolve-chart-fitness"
          height={150}
          data={curves.fitness}
          xMax={max}
          series={[
            { label: 'best', tone: 'strong', width: 2 },
            { label: 'mean', tone: 'muted', dash: [5, 4] },
          ]}
        />
      </Card>
      <Card>
        <Chart
          title="F1 and IoU"
          testId="evolve-chart-quality"
          height={150}
          data={curves.quality}
          xMax={max}
          yRange={[0, 1]}
          series={[
            { label: 'best F1', tone: 'strong', width: 2 },
            { label: 'val F1', tone: 'muted', dash: [5, 4] },
            { label: 'IoU', tone: 'muted', dash: [2, 3] },
          ]}
        />
      </Card>
    </div>
  )
})

const ParetoPlot = memo(function ParetoPlot() {
  const pareto = useEvolve((e) => e.detail?.pareto)
  const population = useEvolve((e) => e.detail?.population)
  const champion = useEvolve((e) => e.detail?.champion ?? null)
  const selected = useEvolve((e) => e.selected)
  const points = useMemo(() => scatterPoints({ pareto: pareto ?? [], population: population ?? [], champion }), [pareto, population, champion])
  return (
    <Card>
      <Scatter points={points} selectedId={selected} onSelect={(id) => useEvolve.getState().select(id)} />
    </Card>
  )
})

/** Centre column: status and controls, live curves, the Pareto scatter and the candidate list. */
export function Monitor() {
  return (
    <div className={s.monitor} data-testid="evolve-monitor">
      <Status />
      <Curves />
      <div className={s.lower}>
        <ParetoPlot />
        <Card flush className={s.candCard}>
          <Candidates />
        </Card>
      </div>
    </div>
  )
}
