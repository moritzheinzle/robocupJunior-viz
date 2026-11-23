import { Link } from 'wouter'
import { useQuery } from '@tanstack/react-query'
import { api } from '../../../api/client'
import { Section, Stat } from '../../../ds'
import { useTopic } from '../../../ws/topics'
import type { components } from '../../../api/schema'
import { SettingField } from '../SettingField'
import type { MazeDoc } from '../map/model'
import s from './Inspector.module.css'

type ArenaMap = components['schemas']['ArenaMap']

export function SceneTab() {
  const map = useTopic<ArenaMap>('arena.map')
  const rev = map?.maze_rev ?? 0
  const { data: doc } = useQuery({
    queryKey: ['arena', 'maze', rev],
    queryFn: async () => {
      const { data, error } = await api.GET('/api/arena/maze')
      if (error || !data) throw new Error('failed to load /api/arena/maze')
      return data as unknown as MazeDoc
    },
    staleTime: Infinity,
  })
  const meta = doc?.metadata
  return (
    <>
      <Section title="Maze">
        <div className={s.mazeName} title={meta?.name} data-testid="maze-name">
          {meta?.name ?? '–'}
        </div>
        <div className={s.stats}>
          <Stat label="Size" value={map ? `${map.cols} × ${map.rows}` : '–'} unit="tiles" />
          <Stat label="Floors" value={map?.floors ?? '–'} />
        </div>
        <div className={s.faint}>Tile {map ? Math.round(map.tile_size_m * 1000) : '–'} mm. Open, generate and edit mazes in the <Link href="/maze">Maze</Link> section.</div>
      </Section>
      <Section title="Materials">
        <SettingField path="arena.scene.wall" label="Walls" />
        <SettingField path="arena.scene.alu" label="Alu posts" />
        <SettingField path="arena.scene.floor" label="Floor" />
      </Section>
      <Section title="Performance & Render">
        <SettingField path="arena.max_fps" label="Max FPS" />
        <SettingField path="arena.lighting.raytraced_fx" label="Raytraced FX" />
      </Section>
    </>
  )
}
