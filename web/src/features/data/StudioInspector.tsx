import { Section, Segmented } from '../../ds'
import { getPath, patchSettings, useSettings } from '../../api/queries/settings'
import { useSchemaField } from '../../lib/useSchemaField'
import { SettingField } from '../arena/SettingField'
import { applyVictimPreset, deleteVictimPreset, saveVictimPreset, useStudioVictims, useVictimPresets } from './api'
import { EnumRow, SegmentField, SelectRow } from './fields'
import { categoryCounts } from './model'
import { PresetList } from './presets'
import s from './Data.module.css'

const AUTO = '__auto'
const CATEGORY_LABEL: Record<string, string> = { all: 'All', smiley: 'Smileys', cognitive: 'Cognitive', fake: 'Fakes' }

/** Category chips with the victim count of the current maze, and the target picker. */
function TargetCard() {
  const { data: settings } = useSettings()
  const { data: info } = useStudioVictims()
  const spec = useSchemaField('data.studio.category')
  const category = settings?.data.studio.category ?? 'all'
  const target = settings?.data.studio.target ?? null
  const victims = info?.victims ?? []
  const counts = categoryCounts(victims)
  const inCategory = victims.filter((v) => category === 'all' || v.category === category)
  return (
    <Section title="Target & mode" card>
      <div className={s.stack}>
        <Segmented
          size="sm"
          aria-label="Victim category"
          className={s.fullSeg}
          value={category}
          onChange={(v) => void patchSettings('data.studio.category', v)}
          options={(spec?.options ?? []).map((o) => ({
            value: o.value,
            label: (
              <>
                {CATEGORY_LABEL[o.value] ?? o.label} <span className={s.count}>{counts[o.value] ?? 0}</span>
              </>
            ),
            title: o.label,
          }))}
        />
        <SelectRow
          label="Target"
          value={target && inCategory.some((v) => v.id === target) ? target : AUTO}
          options={[
            { value: AUTO, label: 'Random in category' },
            ...inCategory.map((v) => ({ value: v.id, label: `${v.subtype} · tile ${v.tile[0]},${v.tile[1]} ${v.wall_side}` })),
          ]}
          onChange={(v) => void patchSettings('data.studio.target', v === AUTO ? null : v)}
        />
        <SettingField path="data.studio.vary_image" label="Vary image" hint="Random smiley/ring style" />
        <SettingField path="data.studio.studio_3tile" label="3-tile studio" hint="Synthetic wall set" />
        <SettingField path="data.studio.include_wall_fakes" label="Wall fakes" hint="Include decoys in All" />
        <EnumRow path="data.studio.classes_preset" label="Classes" hint="Class preset" />
      </div>
    </Section>
  )
}

export function SmileyStyle() {
  const { data } = useSettings()
  const on = Boolean(getPath(data, 'data.studio.smiley.enabled') ?? true)
  return (
    <>
      <SettingField path="data.studio.smiley.enabled" label="Vary style" />
      {on && (
        <>
          <SegmentField path="data.studio.smiley.color_mode" label="Colors" options={{ '0': 'Contrast', '1': 'Dark', '2': 'Vivid', '3': 'Pastel' }} />
          <SettingField path="data.studio.smiley.stroke_min" label="Stroke min" />
          <SettingField path="data.studio.smiley.stroke_max" label="Stroke max" />
          <SettingField path="data.studio.smiley.rot_max_deg" label="Rotation" />
          <SettingField path="data.studio.smiley.vary_eye_shape" label="Eye shapes" />
        </>
      )}
    </>
  )
}
function PoseCard() {
  return (
    <Section title="Pose variance" card>
      <SettingField path="data.studio.pose.dist_min_cm" label="Distance min" />
      <SettingField path="data.studio.pose.dist_max_cm" label="Distance max" />
      <SettingField path="data.studio.pose.yaw_max_deg" label="Yaw max" />
    </Section>
  )
}

function LightingCard() {
  return (
    <Section title="Lighting variance" card>
      <SettingField path="data.studio.lighting.enabled" label="Enabled" />
      <SettingField path="data.studio.lighting.exposure_min" label="Exposure min" />
      <SettingField path="data.studio.lighting.exposure_max" label="Exposure max" />
      <SettingField path="data.studio.lighting.kelvin_min" label="Kelvin min" />
      <SettingField path="data.studio.lighting.kelvin_max" label="Kelvin max" />
      <SettingField path="data.studio.lighting.led_min" label="LED min" />
      <SettingField path="data.studio.lighting.led_max" label="LED max" />
      <SettingField path="data.studio.lighting.overhead_scale_min" label="Overhead min" />
      <SettingField path="data.studio.lighting.overhead_scale_max" label="Overhead max" />
      <SettingField path="data.studio.lighting.diffuser_jitter" label="Diffuser jitter" />
    </Section>
  )
}

function NoiseCard() {
  return (
    <Section title="Noise & sensor" card>
      <SettingField path="data.studio.noise.enabled" label="Enabled" />
      <SettingField path="data.studio.noise.cam_grain_min" label="Grain min" />
      <SettingField path="data.studio.noise.cam_grain_max" label="Grain max" />
      <SettingField path="data.studio.noise.jpeg_quality_min" label="JPEG min" />
      <SettingField path="data.studio.noise.motion_blur_max" label="Motion blur" />
      <SettingField path="data.studio.noise.vignette_max" label="Vignette" />
      <SettingField path="data.studio.noise.chromatic_max" label="Chromatic" />
      <SettingField path="data.studio.noise.surface_noise_min" label="Surface min" />
      <SettingField path="data.studio.noise.surface_noise_max" label="Surface max" />
    </Section>
  )
}

function PresetsCard() {
  const { data: names = [] } = useVictimPresets()
  return (
    <Section title="Presets" card>
      <PresetList
        items={names.map((name) => ({ name }))}
        empty="No saved presets yet."
        onApply={(n) => void applyVictimPreset(n)}
        onDelete={(n) => void deleteVictimPreset(n)}
        onSave={saveVictimPreset}
      />
    </Section>
  )
}

/** Right-hand inspector of the Studio tab (cards). */
export function StudioInspector() {
  return (
    <aside className={s.inspector} aria-label="Studio settings" data-testid="studio-inspector">
      <div className={s.cards}>
        <TargetCard />
        <PoseCard />
        <LightingCard />
        <NoiseCard />
        <Section title="Smiley style" card collapsible defaultOpen={false}>
          <SmileyStyle />
        </Section>
        <PresetsCard />
      </div>
    </aside>
  )
}

