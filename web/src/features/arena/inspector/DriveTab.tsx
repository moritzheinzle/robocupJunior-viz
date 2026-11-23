import { Crosshair, Eraser, Zap } from 'lucide-react'
import { Badge, Button, Meter, Progress, Section, Stat } from '../../../ds'
import { formatPercent } from '../../../lib/format'
import { useTopic } from '../../../ws/topics'
import type { components } from '../../../api/schema'
import { SettingField } from '../SettingField'
import { blinkNow, centerCamera, clearMap } from '../actions'
import s from './Inspector.module.css'

type ArenaState = components['schemas']['ArenaState']

/** Near-wall threshold of the robot's ToF sensors. */
export const TOF_NEAR_MM = 160
const TOF_MAX_MM = 600
const TOF_ROWS: [string, string][] = [
  ['front_left', 'Front L'],
  ['front_right', 'Front R'],
  ['left_front', 'Left F'],
  ['left_rear', 'Left R'],
  ['right_front', 'Right F'],
  ['right_rear', 'Right R'],
  ['back', 'Back'],
]

export function DriveTab() {
  const st = useTopic<ArenaState>('arena.state')
  const v = st?.victims
  return (
    <>
      <Section title="Status">
        <div className={s.statusRow}>
          <Badge variant={st?.nav.auto ? 'neutral' : 'outline'} dot>
            <span data-testid="nav-state">{st?.nav.state ?? '–'}</span>
          </Badge>
          {st?.nav.returning && <Badge variant="outline">returning</Badge>}
          {st?.nav.finished && <Badge variant="outline">finished</Badge>}
        </div>
        <div className={s.coverage}>
          <div className={s.coverageHead}>
            <span>Coverage</span>
            <span className="tnum">
              {st ? `${st.coverage.visited}/${st.coverage.total}` : '–'} · {formatPercent(st ? st.coverage.pct / 100 : null)}
            </span>
          </div>
          <Progress value={st ? st.coverage.pct / 100 : 0} label="Coverage" />
        </div>
        <div className={s.stats}>
          <Stat label="Victims mapped" value={v ? `${v.mapped}` : '–'} unit={v ? `/ ${v.total}` : undefined} />
          <Stat label="Reported" value={v?.reported ?? '–'} />
        </div>
        <div className={s.pose} data-testid="pose-line">
          {st ? `x ${st.pose.x.toFixed(2)}  z ${st.pose.z.toFixed(2)}  yaw ${st.pose.yaw_deg.toFixed(1)}°` : 'pose –'}
        </div>
        <div className={s.signal}>
          <Zap size={12} />
          <span>
            {v?.signaling ? `Signaling ${v.label ?? ''}` : 'Signal idle'}
            {v?.signaling && <span className="tnum"> · {v.timer_s.toFixed(1)} s</span>}
          </span>
        </div>
      </Section>

      <Section title="ToF sensors" actions={<span className={s.faint}>mm</span>}>
        <div className={s.tof}>
          {TOF_ROWS.map(([k, label]) => (
            <Meter className={s.tofRow} key={k} label={label} value={(st?.tof[k] ?? 0) * 1000} max={TOF_MAX_MM} threshold={TOF_NEAR_MM} />
          ))}
        </div>
      </Section>

      <Section title="Speeds">
        <SettingField path="arena.drive.manual_speed" label="Manual" />
        <SettingField path="arena.drive.target_speed" label="Auto" />
      </Section>

      <Section title="Overlays">
        <SettingField path="arena.show_debug_rays" label="ToF rays" />
        <SettingField path="arena.show_3d_map" label="SLAM map" />
        <SettingField path="arena.follow_robot" label="Follow camera" />
        <div className={s.buttons}>
          <Button size="sm" icon={<Crosshair />} onClick={() => void centerCamera()}>
            Center
          </Button>
          <Button size="sm" icon={<Eraser />} onClick={() => void clearMap()}>
            Clear map
          </Button>
        </div>
      </Section>

      <Section title="Victim signaling">
        <SettingField path="arena.signal.enable" label="Stand & blink" />
        <SettingField path="arena.signal.min_frames" label="Min frames" unit="" />
        <SettingField path="arena.signal.frame_window" label="Window" unit="" />
        <SettingField path="arena.signal.blink_duration" label="Blink time" />
        <div className={s.buttons}>
          <Button size="sm" icon={<Zap />} onClick={() => void blinkNow()} data-testid="blink-now">
            Blink now
          </Button>
        </div>
      </Section>

      <Section title="Advanced" collapsible defaultOpen={false}>
        <SettingField path="arena.pid.kp" label="Kp" />
        <SettingField path="arena.pid.ki" label="Ki" />
        <SettingField path="arena.pid.kd" label="Kd" />
        <SettingField path="arena.pid.tof_noise_mm" label="ToF noise" />
        <SettingField path="arena.pid.steering_bias" label="Steer bias" />
        <SettingField path="arena.pid.motor_wobble" label="Wobble" />
        <SettingField path="arena.pid.wall_offset_cm" label="Wall offset" />
      </Section>
    </>
  )
}
