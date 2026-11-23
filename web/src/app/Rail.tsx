import { Moon, Settings, Sun } from 'lucide-react'
import { Link, useLocation } from 'wouter'
import { cx, IconButton, KeyHint, Tooltip, toggleTheme, useTheme } from '../ds'
import { SECTIONS, sectionForPath } from './routes'
import { useUi } from './uiStore'
import s from './Rail.module.css'

export function Rail() {
  const [path] = useLocation()
  const active = sectionForPath(path)?.id
  const theme = useTheme()
  const openSettings = useUi((u) => u.setSettingsOpen)
  return (
    <nav className={s.rail} aria-label="Sections">
      <div className={s.logo} aria-hidden>
        <img className={s.logoImg} src="/parallax-icon.svg" alt="" width={26} height={26} draggable={false} />
      </div>
      <div className={s.group}>
        {SECTIONS.map((sec) => (
          <Tooltip
            key={sec.id}
            side="right"
            delay={200}
            content={
              <>
                {sec.title}
                <KeyHint keys={sec.key} inverted />
              </>
            }
          >
            <Link
              href={sec.path}
              aria-label={sec.title}
              aria-current={active === sec.id ? 'page' : undefined}
              className={cx(s.item, active === sec.id && s.active)}
            >
              {sec.icon}
            </Link>
          </Tooltip>
        ))}
      </div>
      <div className={cx(s.group, s.bottom)}>
        <IconButton
          label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
          icon={theme === 'dark' ? <Sun /> : <Moon />}
          onClick={toggleTheme}
        />
        <IconButton label="Settings" icon={<Settings />} onClick={() => openSettings(true)} />
      </div>
    </nav>
  )
}
