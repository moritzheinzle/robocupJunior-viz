import { Pause, Play } from 'lucide-react'
import { useRef } from 'react'
import type { components } from '../../api/schema'
import { IconButton } from '../../ds'
import { useTopic } from '../../ws/topics'
import { replayPause, replayPlay, replaySeek } from './actions'
import s from './Arena.module.css'

type ArenaState = components['schemas']['ArenaState']

/** Slim transport bar over the bottom of the viewport; visible while the server holds a recorded run. */
export function ReplayBar() {
  const sim = useTopic<ArenaState, ArenaState['sim'] | undefined>('arena.state', (st) => st?.sim)
  const auto = useTopic<ArenaState, boolean>('arena.state', (st) => st?.nav.auto ?? false)
  const last = useRef(0)
  // While auto-explore runs the frames are the live trail; the bar is for a loaded or finished recording.
  if (!sim || sim.replay_len < 2 || (auto && !sim.replay_playing)) return null
  const seek = (idx: number) => {
    const now = performance.now()
    if (now - last.current < 50) return
    last.current = now
    void replaySeek(idx)
  }
  return (
    <div className={s.replay} data-testid="replay-bar">
      <IconButton
        size="sm"
        label={sim.replay_playing ? 'Pause replay' : 'Play replay'}
        icon={sim.replay_playing ? <Pause /> : <Play />}
        onClick={() => void (sim.replay_playing ? replayPause() : replayPlay())}
      />
      <input
        type="range"
        className={s.scrub}
        aria-label="Replay position"
        min={0}
        max={sim.replay_len - 1}
        value={sim.replay_idx}
        onChange={(e) => seek(Number(e.target.value))}
        onPointerUp={(e) => void replaySeek(Number((e.target as HTMLInputElement).value))}
      />
      <span className={`${s.replayIdx} tnum`}>
        {sim.replay_idx + 1} / {sim.replay_len}
      </span>
    </div>
  )
}
