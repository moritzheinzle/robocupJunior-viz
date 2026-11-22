import { Download, FolderOpen, Inbox, Play, Plus, Settings, Trash2, Eye, Maximize, Cpu } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import {
  Badge,
  Button,
  Card,
  ConfirmDialog,
  Dialog,
  EmptyState,
  IconButton,
  KeyHint,
  Menu,
  Meter,
  NumberField,
  Popover,
  Progress,
  PropRow,
  Section,
  Segmented,
  Select,
  Slider,
  SplitPane,
  Stack,
  Stat,
  Switch,
  Table,
  Tabs,
  Toaster,
  Tooltip,
  chartSeries,
  mazeTiles,
  rampColor,
  sequentialRamp,
  setTheme,
  toast,
  useTheme,
  victimTypes,
  getThemeChoice,
  type Column,
  type ThemeChoice,
} from './index'
import s from './Gallery.module.css'

function Block({ id, title, note, children }: { id: string; title: string; note?: string; children: ReactNode }) {
  return (
    <section id={id} className={s.block}>
      <div className={s.blockHead}>
        <h2 className={s.h2}>{title}</h2>
        {note && <p className={s.note}>{note}</p>}
      </div>
      <div className={s.demo}>{children}</div>
    </section>
  )
}

function Cell({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className={s.cell}>
      <div className={s.cellLabel}>{label}</div>
      <div className={s.cellBody}>{children}</div>
    </div>
  )
}

interface RunRow {
  id: string
  name: string
  kind: string
  score: number
  time: number
}

const RUNS: RunRow[] = [
  { id: 'r1', name: 'eval-sample-maze', kind: 'Eval', score: 142, time: 38.2 },
  { id: 'r2', name: 'train-mobilenet', kind: 'Train', score: 0.94, time: 612.0 },
  { id: 'r3', name: 'evolve-cgp-07', kind: 'Evolve', score: 0.81, time: 1804.5 },
  { id: 'r4', name: 'dataset-fast2d', kind: 'Data', score: 5000, time: 21.7 },
]

const COLUMNS: Column<RunRow>[] = [
  { key: 'name', header: 'Run', cell: (r) => r.name, sortValue: (r) => r.name },
  { key: 'kind', header: 'Kind', cell: (r) => <Badge variant="outline">{r.kind}</Badge>, sortValue: (r) => r.kind },
  { key: 'score', header: 'Score', cell: (r) => r.score, sortValue: (r) => r.score, align: 'right', mono: true },
  { key: 'time', header: 'Time (s)', cell: (r) => r.time.toFixed(1), sortValue: (r) => r.time, align: 'right', mono: true },
]

const NAV = [
  ['colors', 'Colours'],
  ['buttons', 'Buttons'],
  ['inputs', 'Inputs'],
  ['sections', 'Sections'],
  ['tabs', 'Tabs'],
  ['table', 'Table'],
  ['feedback', 'Feedback'],
  ['overlays', 'Overlays'],
  ['data', 'Data display'],
  ['layout', 'Layout'],
] as const

export function Gallery() {
  const resolved = useTheme()
  const [choice, setChoice] = useState<ThemeChoice>(getThemeChoice())
  const [seg, setSeg] = useState('3d')
  const [seg2, setSeg2] = useState('a')
  const [slider, setSlider] = useState(40)
  const [commits, setCommits] = useState(0)
  const [num, setNum] = useState(2.5)
  const [sw, setSw] = useState(true)
  const [sel, setSel] = useState('sample')
  const [tab, setTab] = useState('overview')
  const [row, setRow] = useState<string | null>('r2')
  const [dlg, setDlg] = useState(false)
  const [confirm, setConfirm] = useState(false)
  const [open, setOpen] = useState(true)
  const [speed, setSpeed] = useState(30)

  return (
    <div className={s.page}>
      <header className={s.top}>
        <div className={s.topInner}>
          <div className={s.brand}>
            <span className={s.logo} />
            <span className={s.brandText}>Design system</span>
            <Badge variant="outline">{resolved}</Badge>
          </div>
          <nav className={s.nav} aria-label="Gallery sections">
            {NAV.map(([id, label]) => (
              <a key={id} href={`#${id}`}>
                {label}
              </a>
            ))}
          </nav>
          <Segmented
            size="sm"
            aria-label="Theme"
            value={choice}
            onChange={(v) => {
              setChoice(v)
              setTheme(v)
            }}
            options={[
              { value: 'light', label: 'Light' },
              { value: 'dark', label: 'Dark' },
              { value: 'system', label: 'System' },
            ]}
          />
        </div>
      </header>

      <main className={s.main}>
        <div className={s.intro}>
          <h1 className={s.h1}>RCJ Maze Sim design system</h1>
          <p className={s.lead}>
            Monochrome. Colour appears only where it carries meaning: errors, maze tiles, victim types and chart data.
            Inter 13px, JetBrains Mono for numbers, 1px borders, 6px radius, 4px grid.
          </p>
        </div>

        <Block id="colors" title="Colours" note="Neutral tokens, plus domain palettes checked for contrast in both themes.">
          <Stack gap={5}>
            <Cell label="Surfaces and text (tokens)">
              <div className={s.swatchRow}>
                {['bg', 'surface', 'raised', 'hover', 'active', 'border', 'border-strong', 'text-faint', 'text-muted', 'text'].map((t) => (
                  <div key={t} className={s.token}>
                    <div className={s.tokenChip} style={{ background: `var(--${t})` }} />
                    <code>{t}</code>
                  </div>
                ))}
                <div className={s.token}>
                  <div className={s.tokenChip} style={{ background: 'var(--danger)' }} />
                  <code>danger</code>
                </div>
              </div>
            </Cell>
            <Cell label="Maze tiles (fixed by the rules)">
              <div className={s.swatchRow}>
                {Object.entries(mazeTiles).map(([k, v]) => (
                  <div key={k} className={s.token}>
                    <div className={s.tokenChip} style={{ background: v }} />
                    <code>{k}</code>
                  </div>
                ))}
              </div>
            </Cell>
            <Cell label="Victim types">
              <div className={s.swatchRow}>
                {Object.entries(victimTypes[resolved]).map(([k, v]) => (
                  <div key={k} className={s.token}>
                    <div className={s.tokenChip} style={{ background: v }} />
                    <code>{k}</code>
                  </div>
                ))}
              </div>
            </Cell>
            <Cell label="Chart series (8)">
              <div className={s.swatchRow}>
                {chartSeries[resolved].map((c, i) => (
                  <div key={i} className={s.token}>
                    <div className={s.tokenChip} style={{ background: c }} />
                    <code>s{i + 1}</code>
                  </div>
                ))}
              </div>
            </Cell>
            <Cell label="Sequential ramp (confusion matrix)">
              <div className={s.ramp}>
                {sequentialRamp[resolved].map((_, i, a) => (
                  <div key={i} style={{ background: rampColor(i / (a.length - 1), resolved) }} />
                ))}
              </div>
            </Cell>
          </Stack>
        </Block>

        <Block id="buttons" title="Buttons" note="Primary is inverted. Danger only for destructive actions. Icon buttons always carry a tooltip.">
          <Stack gap={5}>
            <Cell label="Variants, medium">
              <Stack row gap={2} wrap align="center">
                <Button>Default</Button>
                <Button variant="primary">Primary</Button>
                <Button variant="ghost">Ghost</Button>
                <Button variant="danger">Danger</Button>
              </Stack>
            </Cell>
            <Cell label="Variants, small">
              <Stack row gap={2} wrap align="center">
                <Button size="sm">Default</Button>
                <Button size="sm" variant="primary">Primary</Button>
                <Button size="sm" variant="ghost">Ghost</Button>
                <Button size="sm" variant="danger">Danger</Button>
              </Stack>
            </Cell>
            <Cell label="Icons, loading, disabled">
              <Stack row gap={2} wrap align="center">
                <Button icon={<Play />} variant="primary">Run eval</Button>
                <Button icon={<Download />}>Export</Button>
                <Button iconRight={<FolderOpen />}>Open</Button>
                <Button loading>Saving</Button>
                <Button loading variant="primary">Training</Button>
                <Button disabled>Disabled</Button>
                <Button disabled variant="primary">Disabled</Button>
              </Stack>
            </Cell>
            <Cell label="Icon buttons (hover for tooltip + key hint; second one is toggled on)">
              <Stack row gap={2} align="center">
                <IconButton label="Settings" icon={<Settings />} keys="," />
                <IconButton label="Camera view" icon={<Eye />} keys="C" active />
                <IconButton label="Fullscreen" icon={<Maximize />} keys={['Shift', 'F']} variant="default" />
                <IconButton label="Delete" icon={<Trash2 />} variant="danger" />
                <IconButton label="Small" icon={<Plus />} size="sm" />
                <IconButton label="Disabled" icon={<Cpu />} disabled />
              </Stack>
            </Cell>
            <Cell label="Key hints">
              <Stack row gap={3} align="center">
                <KeyHint keys="R" />
                <KeyHint keys={['Ctrl', 'K']} />
                <KeyHint keys={['Shift', 'Space']} />
              </Stack>
            </Cell>
          </Stack>
        </Block>

        <Block id="inputs" title="Inputs" note="Property rows align label, control and a reset-to-default slot.">
          <div className={s.twoCol}>
            <Stack gap={5}>
              <Cell label="Segmented">
                <Stack gap={2} align="start">
                  <Segmented value={seg} onChange={setSeg} aria-label="View" options={[{ value: '3d', label: '3D' }, { value: '2d', label: '2D' }, { value: 'split', label: 'Split' }]} />
                  <Segmented size="sm" value={seg2} onChange={setSeg2} aria-label="Mode" options={[{ value: 'a', label: 'Drive' }, { value: 'b', label: 'Scene' }, { value: 'c', label: 'Lights' }, { value: 'd', label: 'Lens', disabled: true }]} />
                </Stack>
              </Cell>
              <Cell label="Select">
                <Stack row gap={2} wrap>
                  <Select aria-label="Maze" value={sel} onChange={setSel} options={[{ value: 'sample', label: 'sample_maze' }, { value: 'practice', label: 'practice-2027' }, { value: 'big', label: 'two-floor' }]} />
                  <Select aria-label="Disabled" value="x" onChange={() => {}} disabled options={[{ value: 'x', label: 'Disabled' }]} />
                  <Select aria-label="Empty" value="" onChange={() => {}} placeholder="Choose model…" options={[{ value: 'a', label: 'A' }]} />
                </Stack>
              </Cell>
              <Cell label="Number field (drag the label, arrow keys, Shift = x10)">
                <Stack row gap={2}>
                  <NumberField className={s.w} label="Speed" value={num} onChange={setNum} min={0} max={10} step={0.1} unit="m/s" />
                  <NumberField className={s.w} label="FOV" value={160} onChange={() => {}} min={90} max={200} unit="°" />
                  <NumberField className={s.w} size="sm" aria-label="Disabled" value={5} onChange={() => {}} disabled />
                </Stack>
              </Cell>
              <Cell label="Switch">
                <Stack row gap={4} align="center">
                  <Switch checked={sw} onChange={setSw} label="Shadows" />
                  <Switch checked={false} onChange={() => {}} label="Off" />
                  <Switch checked disabled onChange={() => {}} label="Disabled" />
                </Stack>
              </Cell>
            </Stack>
            <Card>
              <Stack gap={2}>
                <PropRow label="Speed" modified={speed !== 30} onReset={() => setSpeed(30)}>
                  <Slider aria-label="Speed" value={speed} onChange={setSpeed} onCommit={() => setCommits((c) => c + 1)} min={0} max={100} step={1} unit="%" />
                </PropRow>
                <PropRow label="Exposure" hint="Linear">
                  <Slider aria-label="Exposure" value={slider} onChange={setSlider} min={0} max={100} unit="" />
                </PropRow>
                <PropRow label="Maze">
                  <Select aria-label="Maze 2" value={sel} onChange={setSel} options={[{ value: 'sample', label: 'sample_maze' }, { value: 'practice', label: 'practice-2027' }]} />
                </PropRow>
                <PropRow label="Shadows">
                  <Switch checked={sw} onChange={setSw} aria-label="Shadows" />
                </PropRow>
                <PropRow label="Disabled">
                  <Slider aria-label="Disabled" value={20} onChange={() => {}} min={0} max={100} disabled />
                </PropRow>
                <div className={s.caption}>commits: {commits} (onCommit fires once per drag)</div>
              </Stack>
            </Card>
          </div>
        </Block>

        <Block id="sections" title="Section and Card">
          <div className={s.twoCol}>
            <Card flush>
              <div className={s.pad}>
                <Section title="Robot" actions={<IconButton size="sm" label="Reset" icon={<Settings />} />}>
                  <PropRow label="Max speed"><NumberField aria-label="Max speed" value={0.4} onChange={() => {}} step={0.05} unit="m/s" /></PropRow>
                  <PropRow label="Turn rate"><NumberField aria-label="Turn rate" value={90} onChange={() => {}} unit="°/s" /></PropRow>
                </Section>
                <Section title="Advanced (collapsible)" collapsible defaultOpen={open} actions={<Badge variant="outline">3</Badge>}>
                  <PropRow label="Kp"><NumberField aria-label="Kp" value={1.2} onChange={() => {}} step={0.1} /></PropRow>
                  <PropRow label="Ki"><NumberField aria-label="Ki" value={0} onChange={() => {}} step={0.1} /></PropRow>
                </Section>
                <Section title="Collapsed" collapsible defaultOpen={false}>
                  <PropRow label="Hidden"><Switch checked onChange={() => {}} aria-label="Hidden" /></PropRow>
                </Section>
              </div>
            </Card>
            <Section title="Bordered section" card actions={<Button size="sm" variant="ghost" onClick={() => setOpen(!open)}>Action</Button>}>
              <div className={s.muted}>The same header, drawn as a card for dashboards and settings pages.</div>
            </Section>
          </div>
        </Block>

        <Block id="tabs" title="Tabs">
          <Tabs
            value={tab}
            onChange={setTab}
            actions={<Button size="sm" variant="ghost" icon={<Plus />}>Add</Button>}
            items={[
              { value: 'overview', label: 'Overview', content: <div className={s.muted}>Overview content. Use the arrow keys to move between tabs.</div> },
              { value: 'metrics', label: 'Metrics', content: <div className={s.muted}>Metrics content.</div> },
              { value: 'config', label: 'Config', content: <div className={s.muted}>Config content.</div> },
              { value: 'off', label: 'Disabled', disabled: true, content: <div /> },
            ]}
          />
        </Block>

        <Block id="table" title="Table" note="Sortable headers, sticky header, row selection, arrow-key navigation (Enter or Space selects).">
          <Table aria-label="Runs" columns={COLUMNS} rows={RUNS} rowKey={(r) => r.id} selectedKey={row} onSelect={(k) => setRow(k)} maxHeight={220} />
          <div className={s.gap} />
          <Table aria-label="Empty" columns={COLUMNS} rows={[]} rowKey={(r) => r.id} empty={<EmptyState icon={<Inbox />} title="No runs yet" description="Runs appear here after the first eval." />} />
        </Block>

        <Block id="feedback" title="Feedback">
          <Stack gap={5}>
            <Cell label="Badge">
              <Stack row gap={2} wrap align="center">
                <Badge>Neutral</Badge>
                <Badge variant="outline">Outline</Badge>
                <Badge variant="danger">Danger</Badge>
                <Badge dot>Connected</Badge>
                <Badge dot variant="outline">Idle</Badge>
                <Badge dot variant="danger">Offline</Badge>
              </Stack>
            </Cell>
            <Cell label="Progress (determinate 0 / 45 / 100, indeterminate)">
              <Stack gap={3} style={{ maxWidth: 360 }}>
                <Progress value={0} label="none" />
                <Progress value={0.45} label="half" />
                <Progress value={1} label="done" />
                <Progress label="busy" />
              </Stack>
            </Cell>
            <Cell label="Empty state">
              <Card>
                <EmptyState icon={<Inbox />} title="Nothing here yet" description="Generate a dataset to explore and clean it." action={<Button variant="primary" icon={<Plus />}>Generate</Button>} />
              </Card>
            </Cell>
          </Stack>
        </Block>

        <Block id="overlays" title="Overlays" note="Shadows exist only on popovers.">
          <Stack row gap={2} wrap align="center">
            <Tooltip content={<>Tooltip <KeyHint keys="T" inverted /></>}>
              <Button>Hover me</Button>
            </Tooltip>
            <Popover trigger={<Button>Popover</Button>}>
              <Stack gap={2}>
                <strong>Lens preset</strong>
                <span className={s.muted}>Pick a calibration to apply to both cameras.</span>
                <Select aria-label="Preset" value={sel} onChange={setSel} options={[{ value: 'sample', label: 'Default 160°' }, { value: 'practice', label: 'Calibrated' }]} />
              </Stack>
            </Popover>
            <Menu
              trigger={<Button iconRight={<Settings />}>Menu</Button>}
              items={[
                { label: 'Duplicate', keys: ['Ctrl', 'D'], onSelect: () => toast('Duplicated') },
                { label: 'Export', icon: <Download />, onSelect: () => toast.success('Exported') },
                { type: 'separator' },
                { label: 'Delete', icon: <Trash2 />, danger: true, onSelect: () => toast.error('Deleted') },
              ]}
            />
            <Button onClick={() => setDlg(true)}>Dialog</Button>
            <Button variant="danger" onClick={() => setConfirm(true)}>Confirm dialog</Button>
            <Button onClick={() => toast('Run saved', { description: 'eval-sample-maze' })}>Toast</Button>
            <Button onClick={() => toast.error('Connection lost')}>Error toast</Button>
          </Stack>
          <Dialog open={dlg} onOpenChange={setDlg} title="Rename run" description="Names are shown in the Runs history." footer={<><Button onClick={() => setDlg(false)}>Cancel</Button><Button variant="primary" onClick={() => setDlg(false)}>Save</Button></>}>
            <NumberField label="Order" value={1} onChange={() => {}} />
          </Dialog>
          <ConfirmDialog open={confirm} onOpenChange={setConfirm} destructive title="Delete 12 images?" description="This cannot be undone." confirmLabel="Delete" onConfirm={() => toast('Deleted')} />
        </Block>

        <Block id="data" title="Data display">
          <Stack gap={5}>
            <Cell label="Stat">
              <Stack row gap={10} wrap>
                <Stat label="Coverage" value="87" unit="%" delta={4} deltaLabel="vs last run" />
                <Stat label="Victims found" value="6/8" delta={-1} />
                <Stat label="Time" value="01:24" />
              </Stack>
            </Cell>
            <Cell label="Meter (ToF with near threshold; red = at or below threshold)">
              <Stack gap={2} style={{ maxWidth: 420 }}>
                <Meter label="Front" value={182} max={300} threshold={60} unit="mm" />
                <Meter label="Left" value={44} max={300} threshold={60} unit="mm" />
                <Meter label="Right" value={260} max={300} threshold={60} unit="mm" />
                <Meter label="Rear" value={0.5} max={1} unit="" precision={2} />
              </Stack>
            </Cell>
          </Stack>
        </Block>

        <Block id="layout" title="Layout" note="SplitPane: drag the handle, use arrow keys when focused, double-click to reset. Size persists.">
          <div className={s.splitBox}>
            <SplitPane storageKey="gallery" defaultSize={240} min={140} max={480}>
              <div className={s.pad}><Section title="Inspector"><PropRow label="Speed"><NumberField aria-label="s" value={1} onChange={() => {}} /></PropRow></Section></div>
              <div className={s.pad}><div className={s.muted}>Viewport</div></div>
            </SplitPane>
          </div>
        </Block>
      </main>
      <Toaster />
    </div>
  )
}
