import { FolderOpen, RotateCcw, Save } from 'lucide-react'
import { useState } from 'react'
import { Button, Section } from '../../../ds'
import { SettingField } from '../SettingField'
import { lensLoad, lensReset, lensSave } from '../actions'
import s from './Inspector.module.css'

const KEY = 'rcj.arena.calibPath'

function storedPath(): string {
  try {
    return localStorage.getItem(KEY) ?? 'assets/fisheye_calib.json'
  } catch {
    return 'assets/fisheye_calib.json'
  }
}

export function LensTab() {
  const [path, setPath] = useState(storedPath)
  const remember = (v: string) => {
    setPath(v)
    try {
      localStorage.setItem(KEY, v)
    } catch {
      /* ignore */
    }
  }
  return (
    <>
      <Section title="Optics">
        <SettingField path="arena.lens.fov_deg" label="FOV" />
        <SettingField path="arena.lens.circular_mask" label="Circular mask" />
        <SettingField path="arena.lens.k1" label="k1" />
        <SettingField path="arena.lens.k2" label="k2" />
        <SettingField path="arena.lens.k3" label="k3" />
        <SettingField path="arena.lens.k4" label="k4" />
      </Section>
      <Section title="Center">
        <SettingField path="arena.lens.cx_norm" label="cx" />
        <SettingField path="arena.lens.cy_norm" label="cy" />
      </Section>
      <Section title="Calibration file">
        <input className={s.path} value={path} onChange={(e) => remember(e.target.value)} spellCheck={false} aria-label="Calibration JSON path" />
        <div className={s.buttons}>
          <Button size="sm" icon={<FolderOpen />} onClick={() => void lensLoad(path)}>
            Load
          </Button>
          <Button size="sm" icon={<Save />} onClick={() => void lensSave(path)}>
            Save
          </Button>
          <Button size="sm" icon={<RotateCcw />} onClick={() => void lensReset()} data-testid="lens-reset">
            Reset defaults
          </Button>
        </div>
        <div className={s.faint}>Calibrating from checkerboard images moves to the Robot section.</div>
      </Section>
    </>
  )
}
