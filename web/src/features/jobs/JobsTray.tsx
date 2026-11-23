import { ListChecks, X } from 'lucide-react'
import { Link } from 'wouter'
import { useCancelJob } from '../../api/queries/jobs'
import { Badge, IconButton, Popover, Progress, Spinner } from '../../ds'
import { formatPercent } from '../../lib/format'
import { useUi } from '../../app/uiStore'
import { isActive, useJobs, type JobInfo } from './jobs'
import s from './JobsTray.module.css'

const STATE_BADGE: Record<JobInfo['state'], 'neutral' | 'outline' | 'danger'> = {
  queued: 'outline',
  running: 'neutral',
  succeeded: 'outline',
  failed: 'danger',
  cancelled: 'outline',
}

function JobRow({ job }: { job: JobInfo }) {
  const cancel = useCancelJob()
  const active = isActive(job)
  return (
    <li className={s.row} data-testid="job-row">
      <div className={s.top}>
        <span className={s.title}>{job.title}</span>
        <Badge variant={STATE_BADGE[job.state]} dot={job.state === 'running'}>
          {job.state}
        </Badge>
        {active && (
          <IconButton
            size="sm"
            label="Cancel job"
            icon={<X />}
            disabled={cancel.isPending}
            onClick={() => cancel.mutate(job.id)}
          />
        )}
      </div>
      {active && <Progress value={job.state === 'running' ? job.progress : null} label={`${job.title} progress`} />}
      <div className={s.meta}>
        <span className={s.text}>
          {job.error ?? (job.progress_text || (active ? 'Waiting…' : ''))}
        </span>
        {active && job.progress != null && <span className="tnum">{formatPercent(job.progress)}</span>}
        {job.run_id && (
          <Link href={`/runs/${job.run_id}`} className={s.link}>
            Open run
          </Link>
        )}
      </div>
    </li>
  )
}

/** Status-bar jobs indicator that opens the popover list of every background job. */
export function JobsTray() {
  const jobs = useJobs()
  const open = useUi((u) => u.jobsOpen)
  const setOpen = useUi((u) => u.setJobsOpen)
  const running = jobs.filter(isActive).length
  const shown = jobs.slice(0, 30)
  return (
    <Popover
      open={open}
      onOpenChange={setOpen}
      side="top"
      align="end"
      width={380}
      padded={false}
      trigger={
        <button type="button" className={s.trigger} aria-label={`Jobs: ${running} running`} data-testid="jobs-trigger">
          {running > 0 ? <Spinner size={11} /> : <ListChecks size={13} />}
          <span className="tnum">{running > 0 ? `${running} running` : 'No jobs'}</span>
        </button>
      }
    >
      <div className={s.head}>Jobs</div>
      {shown.length === 0 ? (
        <div className={s.empty}>Background jobs (training, datasets, evals) show up here.</div>
      ) : (
        <ul className={s.list}>
          {shown.map((j) => (
            <JobRow key={j.id} job={j} />
          ))}
        </ul>
      )}
    </Popover>
  )
}
