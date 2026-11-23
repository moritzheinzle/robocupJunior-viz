import { Gamepad2 } from 'lucide-react'
import { useEffect } from 'react'
import { registerCommand } from '../../lib/commands'
import { registerHotkey } from '../../lib/hotkeys'
import { installDriveKeys } from './driveKeys'
import { useDrive } from './driveStore'

/** Drive mode: the toggle command (backtick) and the global key handling. Mounted once in the shell. */
export function DriveCommands(): null {
  useEffect(() => {
    const offKeys = installDriveKeys()
    const offCmd = registerCommand({
      id: 'drive.toggle',
      title: 'Toggle drive mode',
      group: 'General',
      hotkey: '`',
      icon: <Gamepad2 />,
      keywords: ['steer', 'wasd', 'robot', 'keys'],
      run: () => useDrive.getState().toggle(),
    })
    // Help-sheet entry only: the keys themselves are handled by installDriveKeys (capture phase), so `when` never fires this.
    const offHelp = registerHotkey({
      id: 'drive.keys',
      combo: ['W', 'A', 'S', 'D', 'Up', 'Left', 'Down', 'Right'],
      scope: 'global',
      description: 'Drive the robot while drive mode is on (hold)',
      when: () => false,
      run: () => {},
    })
    return () => {
      offHelp()
      offCmd()
      offKeys()
    }
  }, [])
  return null
}
