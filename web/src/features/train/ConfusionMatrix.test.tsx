// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { ConfusionMatrix } from './ConfusionMatrix'

const data = { classes: ['happy', 'sad'], matrix: [[8, 2], [0, 5]] }

afterEach(cleanup)

describe('ConfusionMatrix', () => {
  it('renders every cell with an accessible label and no hue (token mix only)', () => {
    render(<ConfusionMatrix data={data} />)
    const c = screen.getByLabelText('happy predicted as sad: 2 (20%)')
    expect(c.textContent).toBe('2')
    expect(c.getAttribute('style')).toContain('color-mix(in srgb, var(--text)')
    expect(screen.getAllByRole('cell')).toHaveLength(4)
  })
  it('makes only mistake cells clickable', async () => {
    const onCell = vi.fn()
    render(<ConfusionMatrix data={data} onCell={onCell} />)
    await userEvent.click(screen.getByLabelText('happy predicted as sad: 2 (20%)'))
    expect(onCell).toHaveBeenCalledWith('happy', 'sad')
    expect(screen.getByLabelText('happy predicted as happy: 8 (80%)').tagName).toBe('DIV')
  })
})
