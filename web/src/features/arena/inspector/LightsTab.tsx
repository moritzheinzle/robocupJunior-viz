import { Plus, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Button, PropRow, Section, Select } from '../../../ds'
import { useSettings } from '../../../api/queries/settings'
import { SettingField } from '../SettingField'
import { addLight, removeLight } from '../actions'
import s from './Inspector.module.css'

const MAX_LIGHTS = 6

export function LightsTab() {
  const { data } = useSettings()
  const lights = data?.arena.lighting.lights ?? []
  const [sel, setSel] = useState(0)
  useEffect(() => {
    if (sel >= lights.length && lights.length) setSel(lights.length - 1)
  }, [lights.length, sel])
  const i = Math.min(sel, Math.max(0, lights.length - 1))
  const p = (k: string) => `arena.lighting.lights.${i}.${k}`

  return (
    <>
      <Section
        title="Overhead lights"
        actions={
          <>
            <Button size="sm" variant="ghost" icon={<Plus />} disabled={lights.length >= MAX_LIGHTS} onClick={() => void addLight()} data-testid="light-add">
              Add
            </Button>
            <Button
              size="sm"
              variant="ghost"
              icon={<Trash2 />}
              disabled={lights.length <= 1}
              onClick={() => void removeLight(i)}
              aria-label="Remove selected light"
            />
          </>
        }
      >
        {lights.length > 0 && (
          <>
            <PropRow label="Light">
              <Select
                size="sm"
                aria-label="Select light"
                className={s.fullSelect}
                value={String(i)}
                onChange={(v) => setSel(Number(v))}
                options={lights.map((l, k) => ({ value: String(k), label: `Light ${k + 1}${l.enabled ? '' : ' (off)'}` }))}
              />
            </PropRow>
            <SettingField path={p('enabled')} label="Enabled" />
            <SettingField path={p('intensity')} label="Intensity" />
            <SettingField path={p('kelvin')} label="Color temp" />
            <SettingField path={p('height')} label="Height" />
            <SettingField path={p('offset_x')} label="Offset X" />
            <SettingField path={p('offset_z')} label="Offset Z" />
            <SettingField path={p('size')} label="Panel size" />
          </>
        )}
      </Section>

      <Section title="Scene light">
        <SettingField path="arena.lighting.show_fixtures" label="Show fixtures" />
        <SettingField path="arena.lighting.arena_quality" label="Arena quality" />
        <SettingField path="arena.lighting.fisheye_quality" label="Fisheye quality" />
        <SettingField path="arena.lighting.hdr_bloom" label="HDR bloom" />
        <SettingField path="arena.lighting.bloom_intensity" label="Bloom" />
        <SettingField path="arena.lighting.exposure" label="Exposure" />
      </Section>

      <Section title="Robot LEDs">
        <SettingField path="arena.lighting.led_left_brightness" label="Left" />
        <SettingField path="arena.lighting.led_right_brightness" label="Right" />
      </Section>

      <Section title="Advanced" collapsible defaultOpen={false}>
        <SettingField path="arena.lighting.raytraced_fx" label="Raytraced FX" />
        <SettingField path="arena.lighting.rt_reflections" label="RT reflections" />
        <SettingField path="arena.lighting.rt_soft_shadows_gi" label="RT shadows & GI" />
        <SettingField path="arena.lighting.material_detail" label="Material detail" />
        <SettingField path="arena.lighting.shadow_softness" label="Shadow soft" />
        <SettingField path="arena.lighting.bounce_intensity" label="Floor bounce" />
        <SettingField path="arena.lighting.surface_noise" label="Surface noise" />
        <SettingField path="arena.lighting.led_falloff" label="LED falloff" />
        <SettingField path="arena.lighting.led_cone_deg" label="LED cone" />
      </Section>
    </>
  )
}
