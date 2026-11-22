import { chartSeries, type ResolvedTheme } from '../../../ds'

/** Categorical colour of a class (data colour: it identifies the class, not decoration). */
export function classColor(order: readonly string[], label: string, theme: ResolvedTheme): string {
  const i = order.indexOf(label)
  const pal = chartSeries[theme]
  return pal[(i < 0 ? 0 : i) % pal.length]
}
