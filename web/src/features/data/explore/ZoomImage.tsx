import { Minus, Plus, Scan } from 'lucide-react'
import { useState } from 'react'
import { Button, cx } from '../../../ds'
import s from './Explore.module.css'

const STEPS = [1, 2, 3, 4, 6, 8, 12, 16, 24]

export interface ZoomImageProps {
  src: string
  alt: string
  className?: string
  testId?: string
}

/** A sample image that stays pixelated: fit-to-box, or an integer-ish zoom with scrolling (Ctrl+wheel zooms too). */
export function ZoomImage({ src, alt, className, testId }: ZoomImageProps) {
  const [zoom, setZoom] = useState<number | null>(null) // null = fit
  const [nat, setNat] = useState<{ w: number; h: number } | null>(null)

  const step = (dir: 1 | -1) =>
    setZoom((z) => {
      if (z == null) return dir > 0 ? STEPS[0] : null
      const i = STEPS.indexOf(z)
      const n = i + dir
      return n < 0 ? null : STEPS[Math.min(STEPS.length - 1, n)]
    })

  return (
    <div className={cx(s.zoomBox, className)}>
      <div
        className={cx(s.zoomStage, zoom == null && s.zoomFit)}
        onWheel={(e) => {
          if (e.ctrlKey || e.metaKey) {
            e.preventDefault()
            step(e.deltaY < 0 ? 1 : -1)
          }
        }}
      >
        <img
          src={src}
          alt={alt}
          data-testid={testId}
          className={s.zoomImg}
          draggable={false}
          onLoad={(e) => setNat({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
          style={zoom != null && nat ? { width: nat.w * zoom, height: nat.h * zoom } : undefined}
        />
      </div>
      <div className={s.zoomBar}>
        <Button size="sm" variant="ghost" icon={<Minus />} aria-label="Zoom out" onClick={() => step(-1)} disabled={zoom == null} />
        <span className={s.zoomReadout}>{zoom == null ? 'Fit' : `${zoom}x`}</span>
        <Button size="sm" variant="ghost" icon={<Plus />} aria-label="Zoom in" onClick={() => step(1)} disabled={zoom === STEPS[STEPS.length - 1]} />
        <Button size="sm" variant="ghost" icon={<Scan />} aria-label="Fit" onClick={() => setZoom(null)} disabled={zoom == null} />
        {nat && (
          <span className={s.zoomReadout}>
            {nat.w}x{nat.h}px
          </span>
        )}
      </div>
    </div>
  )
}
