import { Bot, Box, Brain, Database, Eye, Gauge, Grid3x3, History } from 'lucide-react'
import type { ReactNode } from 'react'

export type SectionId = 'arena' | 'maze' | 'data' | 'train' | 'vision' | 'runs' | 'robot' | 'benchmark'

export interface Section {
  id: SectionId
  title: string
  /** Hotkey digit. */
  key: string
  path: string
  icon: ReactNode
  /** One line shown on the placeholder screen. */
  blurb: string
}

export const SECTIONS: Section[] = [
  { id: 'arena', title: 'Arena', key: '1', path: '/arena', icon: <Box />, blurb: 'Drive the robot in 3D/2D, watch the fisheye cameras with detections and run evals.' },
  { id: 'maze', title: 'Maze', key: '2', path: '/maze', icon: <Grid3x3 />, blurb: 'Paint tiles, walls and victims, validate against the 2027 rules, generate and import mazes.' },
  { id: 'data', title: 'Data', key: '3', path: '/data', icon: <Database />, blurb: 'Capture victims, generate Fast 2D or 3D PBR datasets, then explore and clean them.' },
  { id: 'train', title: 'Train', key: '4', path: '/train', icon: <Brain />, blurb: 'Train CNNs with live curves and a confusion matrix, then test the ONNX export.' },
  { id: 'vision', title: 'Vision', key: '5', path: '/vision', icon: <Eye />, blurb: 'Build node-graph vision pipelines, preview them live, export C++ and evolve ROI pipelines.' },
  { id: 'runs', title: 'Runs', key: '6', path: '/runs', icon: <History />, blurb: 'Browse every eval, training, evolution and dataset run and compare them side by side.' },
  { id: 'robot', title: 'Robot', key: '7', path: '/robot', icon: <Bot />, blurb: 'Connect the CM5, deploy models, watch telemetry, calibrate cameras and manage power.' },
  { id: 'benchmark', title: 'Benchmark', key: '8', path: '/benchmark', icon: <Gauge />, blurb: 'Rank vision pipelines across mazes and lighting presets by victim F1, time to find and vision cost.' },
]

export const DEFAULT_PATH = '/arena'

/** Section for a URL path (`/data/foo` -> data), or null (e.g. /__ds). */
export function sectionForPath(path: string): Section | null {
  const seg = path.split('/')[1]
  return SECTIONS.find((s) => s.id === seg) ?? null
}
