import { Toaster as Sonner, toast } from 'sonner'
import { useTheme } from '../theme'
import s from './Toast.module.css'

export { toast }

/** Mount once near the app root. Themed through ds tokens. */
export function Toaster() {
  const theme = useTheme()
  return (
    <Sonner
      theme={theme}
      position="bottom-right"
      gap={8}
      toastOptions={{
        unstyled: true,
        classNames: {
          toast: s.toast,
          title: s.title,
          description: s.description,
          actionButton: s.action,
          cancelButton: s.action,
          error: s.error,
        },
      }}
    />
  )
}
