import { useMemo, useState } from 'react'
import { Segmented } from '../../../ds'
import { countWalls, headingDeg, tileInfo, wallSegments, type EvalMapData, type WallKind } from './mapModel'
import s from './EvalMap.module.css'

const KIND_LABEL: Record<WallKind, string> = {
  mapped: 'Mapped wall',
  false: 'False wall',
  missed: 'Missed wall',
  unknown: 'Not reached',
}

/** Legend line sample: same class and stroke as the map (the line style carries the meaning, not colour). */
function Swatch({ kind }: { kind: WallKind }) {
  return (
    <svg className={s.swatch} viewBox="0 0 28 8" aria-hidden="true">
      <line x1="1" y1="4" x2="27" y2="4" className={s[kind]} />
    </svg>
  )
}

interface Props {
  map: EvalMapData
  /** Title line: "Live" or "Final" plus the pipeline. */
  title: string
}

/** Top-down SLAM map of an evaluation: real walls versus walls the ToF sensors found, mapped tiles, victims, robot. */
export function EvalMap({ map, title }: Props) {
  const [floor, setFloor] = useState(0)
  const [tile, setTile] = useState<{ col: number; row: number } | null>(null)
  const f = Math.min(floor, map.floors - 1)
  const segs = useMemo(() => wallSegments(map, f), [map, f])
  const counts = useMemo(() => countWalls(segs), [segs])
  const visited = useMemo(() => new Set(map.visited.filter((v) => v[2] === f).map((v) => `${v[0]},${v[1]}`)), [map, f])
  const info = tile ? tileInfo(map, tile.col, tile.row, f) : null
  const path = map.path.filter((p) => p[2] === f).map((p) => `${(p[0] / map.tile_size_m).toFixed(3)},${(p[1] / map.tile_size_m).toFixed(3)}`)
  const robot = map.robot && map.robot.floor === f ? map.robot : null
  const tiles: { c: number; r: number }[] = []
  for (let r = 0; r < map.rows; r++) for (let c = 0; c < map.cols; c++) tiles.push({ c, r })
  const pad = 0.08

  return (
    <div className={s.wrap} data-testid="eval-map" data-final={map.final ? '1' : '0'}>
      <div className={s.head}>
        <span className={s.title} title={title}>
          {title}
        </span>
        <span className={`${s.stat} tnum`}>
          {map.sim_time_s.toFixed(0)} s · {map.coverage_pct.toFixed(0)}%
        </span>
        {map.floors > 1 && (
          <Segmented
            size="sm"
            aria-label="Floor"
            value={String(f)}
            onChange={(v) => setFloor(Number(v))}
            options={Array.from({ length: map.floors }, (_, i) => ({ value: String(i), label: `F${i}` }))}
          />
        )}
      </div>
      <div className={s.canvas}>
        <svg
          className={s.svg}
          viewBox={`${-pad} ${-pad} ${map.cols + 2 * pad} ${map.rows + 2 * pad}`}
          role="img"
          aria-label={`${title}: ${counts.mapped} walls mapped, ${counts.false} false, ${counts.missed} missed`}
          preserveAspectRatio="xMidYMid meet"
        >
          {tiles.map(({ c, r }) => (
            <rect
              key={`${c},${r}`}
              x={c}
              y={r}
              width={1}
              height={1}
              className={visited.has(`${c},${r}`) ? s.tileSeen : s.tile}
              data-visited={visited.has(`${c},${r}`) ? '1' : '0'}
              onClick={() => setTile(tile && tile.col === c && tile.row === r ? null : { col: c, row: r })}
            />
          ))}
          {path.length > 1 && <polyline className={s.path} points={path.join(' ')} />}
          {segs.map((g, i) => (
            <line key={i} x1={g.x1} y1={g.y1} x2={g.x2} y2={g.y2} className={s[g.kind]} data-wall={g.kind} />
          ))}
          {map.victims_gt
            .filter((v) => v.floor === f)
            .map((v, i) => (
              <rect key={`g${i}`} x={v.col + 0.36} y={v.row + 0.36} width={0.28} height={0.28} className={s.victimGt} />
            ))}
          {map.victims_mapped
            .filter((v) => v.floor === f)
            .map((v, i) => (
              <circle key={`m${i}`} cx={v.col + 0.5} cy={v.row + 0.5} r={0.11} className={s.victimMapped} />
            ))}
          {tile && <rect x={tile.col} y={tile.row} width={1} height={1} className={s.selected} pointerEvents="none" />}
          {robot && (
            <g
              transform={`translate(${robot.x / map.tile_size_m} ${robot.z / map.tile_size_m}) rotate(${headingDeg(robot.yaw_rad)})`}
              data-testid="eval-map-robot"
            >
              <polygon points="0,-0.2 0.14,0.14 -0.14,0.14" className={s.robot} />
            </g>
          )}
        </svg>
      </div>
      <div className={s.info} data-testid="eval-map-tile">
        {info ? (
          <span className="tnum">
            Tile {info.col},{info.row}: real [{info.gt.join(', ') || 'none'}] · ToF [{info.tof.join(', ') || 'none'}]
            {info.visited ? '' : ' · not reached'}
          </span>
        ) : (
          <span>Click a tile to compare its real and ToF walls.</span>
        )}
      </div>
      <ul className={s.legend} aria-label="Map legend">
        {(['mapped', 'false', 'missed', 'unknown'] as const).map((k) => (
          <li key={k} data-testid={`legend-${k}`}>
            <Swatch kind={k} />
            <span>{KIND_LABEL[k]}</span>
            <span className={`${s.count} tnum`}>{counts[k]}</span>
          </li>
        ))}
        <li>
          <svg className={s.swatch} viewBox="0 0 28 8" aria-hidden="true">
            <rect x="1" y="1" width="6" height="6" className={s.tileSeen} />
          </svg>
          <span>Mapped tile</span>
        </li>
        <li>
          <svg className={s.swatch} viewBox="0 0 28 8" aria-hidden="true">
            <rect x="9" y="1" width="6" height="6" className={s.victimGt} vectorEffect="non-scaling-stroke" />
            <circle cx="21" cy="4" r="3" className={s.victimMapped} />
          </svg>
          <span>Victim: real / mapped</span>
        </li>
      </ul>
    </div>
  )
}
