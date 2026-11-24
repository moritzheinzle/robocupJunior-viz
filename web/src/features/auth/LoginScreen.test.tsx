// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { useAuth } from './authStore'
import { LoginScreen } from './LoginScreen'

beforeEach(() => {
  useAuth.setState({ status: 'locked', busy: false, error: null })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('LoginScreen', () => {
  it('submits the entered token and disables empty submissions', async () => {
    const user = userEvent.setup()
    const login = vi.fn().mockResolvedValue(true)
    useAuth.setState({ login })

    render(<LoginScreen />)
    const submit = screen.getByRole('button', { name: 'Sign in' }) as HTMLButtonElement
    expect(submit.disabled).toBe(true)

    await user.type(screen.getByLabelText('Access token'), 'my-secret')
    expect(submit.disabled).toBe(false)
    await user.click(submit)

    expect(login).toHaveBeenCalledWith('my-secret')
  })

  it('displays an authentication error alert', () => {
    useAuth.setState({ error: 'Invalid token' })
    render(<LoginScreen />)
    expect(screen.getByRole('alert').textContent).toBe('Invalid token')
  })
})
