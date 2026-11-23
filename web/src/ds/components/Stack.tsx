import type { ComponentProps } from 'react'

export interface StackProps extends ComponentProps<'div'> {
  /** Row layout instead of column. */
  row?: boolean
  /** Gap in 4px units (default 2 = 8px). */
  gap?: number
  align?: 'start' | 'center' | 'end' | 'stretch' | 'baseline'
  justify?: 'start' | 'center' | 'end' | 'between'
  wrap?: boolean
}

export function Stack({ row, gap = 2, align, justify, wrap, style, ...rest }: StackProps) {
  const j = justify === 'between' ? 'space-between' : justify === 'start' || justify === 'end' ? `flex-${justify}` : justify
  const a = align === 'start' || align === 'end' ? `flex-${align}` : align
  return (
    <div
      style={{
        display: 'flex',
        flexDirection: row ? 'row' : 'column',
        gap: gap * 4,
        alignItems: a,
        justifyContent: j,
        flexWrap: wrap ? 'wrap' : undefined,
        ...style,
      }}
      {...rest}
    />
  )
}
