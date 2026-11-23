import { cx } from '../../ds'
import { frameImageUrl, type Cam, type FrameDetail } from './debugModel'
import s from './EvalDebug.module.css'

interface Props {
  runId: string
  combo: string
  frame: number
  cam: Cam
  detail: FrameDetail | undefined
  node: number | null
  onNode: (id: number | null) => void
}

/** Every graph node of the selected frame (id, op, info, ms); selecting one shows its preview below. */
export function DebugNodes({ runId, combo, frame, cam, detail, node, onNode }: Props) {
  const nodes = detail?.nodes ?? []
  const sel = nodes.find((n) => n.id === node)
  return (
    <div className={s.nodes} data-testid="debug-nodes">
      <div className={s.listHead}>
        <span>Graph nodes</span>
        {detail && <span className={s.dim}>{detail.eval_ms ? `${detail.eval_ms.toFixed(0)} ms` : 'cached'}</span>}
      </div>
      {!nodes.length ? (
        <p className={s.dim}>No frame loaded.</p>
      ) : (
        <ul className={s.nodeList} role="listbox" aria-label="Graph nodes">
          {nodes.map((n) => (
            <li key={n.id} role="option" aria-selected={n.id === node} className={cx(s.nodeRow, n.id === node && s.rowActive, !n.has_preview && s.rowDim)}>
              <button type="button" disabled={!n.has_preview} onClick={() => onNode(n.id === node ? null : n.id)} data-testid={`debug-node-${n.id}`}>
                <span className={s.nodeTitle}>{n.title}{n.bypass ? ' (bypass)' : ''}</span>
                <span className={s.nodeInfo} title={n.info}>{n.info || n.op}</span>
                <span className={s.mono}>{n.ms.toFixed(1)}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {sel && detail && detail.frame === frame && detail.cam === cam && (
        <figure className={s.preview} data-testid="debug-node-preview">
          <img src={frameImageUrl(runId, combo, frame, cam, sel.id)} alt={`${sel.title} preview`} />
          <figcaption>{sel.title} · {sel.op} · {sel.info}</figcaption>
        </figure>
      )}
    </div>
  )
}
