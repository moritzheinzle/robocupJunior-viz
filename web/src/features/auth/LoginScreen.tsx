import { Lock } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { Button } from '../../ds'
import { useAuth } from './authStore'
import s from './LoginScreen.module.css'

export function LoginScreen() {
  const [token, setToken] = useState('')
  const busy = useAuth((a) => a.busy)
  const error = useAuth((a) => a.error)
  const login = useAuth((a) => a.login)

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!token.trim() || busy) return
    void login(token.trim())
  }

  return (
    <main className={s.backdrop}>
      <form className={s.card} onSubmit={submit}>
        <div className={s.head}>
          <span className={s.icon} aria-hidden="true">
            <Lock size={16} />
          </span>
          <div>
            <h1 className={s.title}>RCJ Maze Sim</h1>
            <p className={s.subtitle}>Enter the server access token to continue.</p>
          </div>
        </div>

        <label className={s.label} htmlFor="rcj-auth-token">
          Access token
        </label>
        <input
          id="rcj-auth-token"
          className={s.input}
          type="password"
          autoComplete="current-password"
          autoFocus
          value={token}
          onChange={(e) => setToken(e.target.value)}
          placeholder="RCJ_TOKEN"
          disabled={busy}
        />

        {error && (
          <p className={s.error} role="alert">
            {error}
          </p>
        )}

        <Button variant="primary" type="submit" disabled={busy || !token.trim()} className={s.submit}>
          {busy ? 'Signing in…' : 'Sign in'}
        </Button>
      </form>
    </main>
  )
}
