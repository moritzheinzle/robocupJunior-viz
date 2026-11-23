/**
 * Domain colours. Colour is allowed only where it carries meaning. Together with tokens.css this is the
 * only place colour literals may live (enforced by colors-guard.test.ts).
 */
import type { ResolvedTheme } from './theme'

type Themed<T> = Record<ResolvedTheme, T>

/** Maze tile colours are fixed by the RCJ 2027 rules and identical in both themes. */
export const mazeTiles = {
  standard: '#f5f5f5',
  silver: '#a8adb3',
  black: '#101010',
  blue: '#2f6fd6',
  red: '#d12e2e',
} as const

/** Wall and grid colours for the 2D maze view (neutral, theme-dependent). */
export const mazeLines: Themed<{ wall: string; grid: string }> = {
  light: { wall: '#0a0a0a', grid: '#d4d4d4' },
  dark: { wall: '#ededed', grid: '#363636' },
}

export const victimTypes: Themed<Record<'happy' | 'sad' | 'neutral' | 'cognitive' | 'fake', string>> = {
  light: { happy: '#059669', sad: '#2563eb', neutral: '#d97706', cognitive: '#7c3aed', fake: '#db2777' },
  dark: { happy: '#34d399', sad: '#60a5fa', neutral: '#fbbf24', cognitive: '#a78bfa', fake: '#f472b6' },
}

/** Cognitive victim ring colours by ring value (-2 black .. +2 blue); the sum of the rings gives the victim state. */
export const cognitiveRings = {
  '-2': '#212121',
  '-1': '#d32f2f',
  '0': '#fbc02d',
  '1': '#388e3c',
  '2': '#1976d2',
} as const

/** Default smiley drawing colours of a new victim (the 3D renderer's defaults). */
export const smileyDefaults = { stroke_color: '#222222', bg_color: '#f5f5f5' } as const

/** Overlay strokes of the eval detector debug view, drawn over camera frames: ground truth, ROI, rejected contour, detection. */
export const debugOverlay: Themed<Record<'gt' | 'roi' | 'candidate' | 'detect', string>> = {
  light: { gt: '#059669', roi: '#d97706', candidate: '#2563eb', detect: '#db2777' },
  dark: { gt: '#34d399', roi: '#fbbf24', candidate: '#60a5fa', detect: '#f472b6' },
}

/** 8-colour categorical series, each >= 3:1 against its theme background. */
export const chartSeries: Themed<readonly string[]> = {
  light: ['#2563eb', '#d97706', '#059669', '#dc2626', '#7c3aed', '#db2777', '#0891b2', '#4d7c0f'],
  dark: ['#60a5fa', '#fbbf24', '#34d399', '#f87171', '#a78bfa', '#f472b6', '#22d3ee', '#a3e635'],
}

/** Sequential ramp (low to high) for confusion matrices and heatmaps. */
export const sequentialRamp: Themed<readonly string[]> = {
  light: ['#eff6ff', '#dbeafe', '#bfdbfe', '#93c5fd', '#60a5fa', '#3b82f6', '#2563eb', '#1d4ed8', '#1e3a8a'],
  dark: ['#0f1b33', '#14284d', '#1a3a6e', '#1f4f96', '#2a66bf', '#3b82f6', '#60a5fa', '#93c5fd', '#dbeafe'],
}

/** Backgrounds the palettes are checked against (mirror tokens.css `--bg` / `--surface`). */
export const themeBackgrounds: Themed<{ bg: string; surface: string }> = {
  light: { bg: '#ffffff', surface: '#fafafa' },
  dark: { bg: '#0a0a0a', surface: '#111111' },
}

function hex(c: string): [number, number, number] {
  const n = parseInt(c.slice(1), 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

/** Interpolated sequential colour for t in [0, 1]. */
export function rampColor(t: number, theme: ResolvedTheme): string {
  const r = sequentialRamp[theme]
  const x = Math.min(1, Math.max(0, t)) * (r.length - 1)
  const i = Math.min(r.length - 2, Math.floor(x))
  const f = x - i
  const a = hex(r[i])
  const b = hex(r[i + 1])
  const m = a.map((v, k) => Math.round(v + (b[k] - v) * f))
  return `rgb(${m[0]} ${m[1]} ${m[2]})`
}

export function luminance(c: string): number {
  const ch = hex(c).map((v) => {
    const s = v / 255
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4
  })
  return 0.2126 * ch[0] + 0.7152 * ch[1] + 0.0722 * ch[2]
}

/** WCAG contrast ratio between two #rrggbb colours. */
export function contrast(a: string, b: string): number {
  const la = luminance(a)
  const lb = luminance(b)
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)
}
