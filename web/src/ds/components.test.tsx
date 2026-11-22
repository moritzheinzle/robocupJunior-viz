// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { Plus } from 'lucide-react'
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { Gallery } from './Gallery'
import {
  Badge,
  Button,
  Card,
  EmptyState,
  IconButton,
  KeyHint,
  Meter,
  NumberField,
  Progress,
  PropRow,
  Section,
  Segmented,
  Select,
  Slider,
  SplitPane,
  Stat,
  Switch,
  Table,
  Tabs,
  setTheme,
  type Column,
} from './index'

afterEach(() => {
  cleanup()
  document.documentElement.removeAttribute('data-theme')
  localStorage.clear()
})

const noop = () => {}

function Everything() {
  return (
    <div>
      <Button>b</Button>
      <Button variant="primary" loading>
        p
      </Button>
      <IconButton label="ib" icon={<Plus />} keys="R" />
      <Segmented value="a" onChange={noop} options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }]} />
      <Slider value={5} onChange={noop} min={0} max={10} />
      <NumberField label="n" value={1} onChange={noop} />
      <Switch checked onChange={noop} label="sw" />
      <Select value="a" onChange={noop} options={[{ value: 'a', label: 'A' }]} />
      <Card>c</Card>
      <Section title="s" collapsible>
        x
      </Section>
      <PropRow label="p" modified onReset={noop}>
        v
      </PropRow>
      <Tabs value="a" onChange={noop} items={[{ value: 'a', label: 'A', content: 'ca' }]} />
      <Table columns={[{ key: 'k', header: 'K', cell: (r: { k: string }) => r.k }]} rows={[{ k: 'row' }]} rowKey={(r) => r.k} />
      <Badge dot>b</Badge>
      <Progress value={0.5} />
      <Progress />
      <Meter value={5} max={10} threshold={3} />
      <Stat label="l" value="1" delta={2} />
      <EmptyState title="e" />
      <KeyHint keys={['Ctrl', 'K']} />
      <SplitPane>{['L', 'R']}</SplitPane>
    </div>
  )
}

describe('smoke render', () => {
  for (const theme of ['light', 'dark'] as const) {
    it(`renders every component in ${theme}`, () => {
      setTheme(theme)
      const { container } = render(<Everything />)
      expect(document.documentElement.getAttribute('data-theme')).toBe(theme)
      expect(container.querySelectorAll('button').length).toBeGreaterThan(5)
      expect(screen.getAllByRole('progressbar')).toHaveLength(2)
    })
    it(`renders the gallery in ${theme}`, () => {
      setTheme(theme)
      render(<Gallery />)
      expect(screen.getByText('RCJ Maze Sim design system')).toBeTruthy()
    })
  }
})

describe('theme', () => {
  it('persists the choice in localStorage', () => {
    setTheme('dark')
    expect(localStorage.getItem('rcj.theme')).toBe('dark')
    setTheme('system')
    expect(localStorage.getItem('rcj.theme')).toBeNull()
    expect(document.documentElement.hasAttribute('data-theme')).toBe(false)
  })
})

describe('Segmented keyboard', () => {
  it('moves focus with arrow keys and selects with Enter', async () => {
    const onChange = vi.fn()
    const user = userEvent.setup()
    function T() {
      const [v, setV] = useState('a')
      return (
        <Segmented
          aria-label="seg"
          value={v}
          onChange={(x) => (setV(x), onChange(x))}
          options={[{ value: 'a', label: 'A' }, { value: 'b', label: 'B' }, { value: 'c', label: 'C' }]}
        />
      )
    }
    render(<T />)
    await user.tab()
    expect(document.activeElement?.textContent).toBe('A')
    await user.keyboard('{ArrowRight}')
    expect(document.activeElement?.textContent).toBe('B')
    await user.keyboard('{Enter}')
    expect(onChange).toHaveBeenCalledWith('b')
    expect(screen.getByRole('radio', { name: 'B' }).getAttribute('data-state')).toBe('on')
  })
})

describe('Tabs keyboard', () => {
  it('arrow keys move between tabs and activate them', async () => {
    const user = userEvent.setup()
    function T() {
      const [v, setV] = useState('a')
      return (
        <Tabs
          value={v}
          onChange={setV}
          items={[
            { value: 'a', label: 'One', content: 'content-a' },
            { value: 'b', label: 'Two', content: 'content-b' },
          ]}
        />
      )
    }
    render(<T />)
    await user.tab()
    expect(document.activeElement?.textContent).toBe('One')
    await user.keyboard('{ArrowRight}')
    expect(document.activeElement?.textContent).toBe('Two')
    expect(screen.getByText('content-b')).toBeTruthy()
  })
})

interface R {
  id: string
  n: number
}

describe('Table keyboard and sorting', () => {
  const cols: Column<R>[] = [
    { key: 'id', header: 'ID', cell: (r) => r.id, sortValue: (r) => r.id },
    { key: 'n', header: 'N', cell: (r) => r.n, sortValue: (r) => r.n },
  ]
  const rows: R[] = [
    { id: 'a', n: 3 },
    { id: 'b', n: 1 },
    { id: 'c', n: 2 },
  ]

  it('navigates rows with arrows and selects with Enter', async () => {
    const onSelect = vi.fn()
    const user = userEvent.setup()
    render(<Table columns={cols} rows={rows} rowKey={(r) => r.id} onSelect={onSelect} />)
    const body = screen.getAllByRole('row').slice(1)
    body[0].focus()
    await user.keyboard('{ArrowDown}')
    expect(document.activeElement).toBe(body[1])
    await user.keyboard('{ArrowDown}{ArrowUp}{End}')
    expect(document.activeElement).toBe(body[2])
    await user.keyboard('{Enter}')
    expect(onSelect).toHaveBeenCalledWith('c', rows[2])
  })

  it('sorts when a header is clicked (asc, desc, none)', async () => {
    const user = userEvent.setup()
    render(<Table columns={cols} rows={rows} rowKey={(r) => r.id} />)
    const order = () => screen.getAllByRole('row').slice(1).map((r) => r.textContent)
    await user.click(screen.getByRole('button', { name: 'N' }))
    expect(order()).toEqual(['b1', 'c2', 'a3'])
    await user.click(screen.getByRole('button', { name: 'N' }))
    expect(order()).toEqual(['a3', 'c2', 'b1'])
    await user.click(screen.getByRole('button', { name: 'N' }))
    expect(order()).toEqual(['a3', 'b1', 'c2'])
  })
})

describe('NumberField', () => {
  it('steps with arrow keys and commits typed values clamped to the range', async () => {
    const onChange = vi.fn()
    const onCommit = vi.fn()
    const user = userEvent.setup()
    render(<NumberField aria-label="n" value={5} min={0} max={10} step={1} onChange={onChange} onCommit={onCommit} />)
    const input = screen.getByRole('textbox', { name: 'n' })
    input.focus()
    await user.keyboard('{ArrowUp}')
    expect(onChange).toHaveBeenLastCalledWith(6)
    await user.keyboard('{Shift>}{ArrowUp}{/Shift}')
    expect(onChange).toHaveBeenLastCalledWith(10)
    await user.clear(input)
    await user.type(input, '99{Enter}')
    expect(onCommit).toHaveBeenLastCalledWith(10)
  })
})
