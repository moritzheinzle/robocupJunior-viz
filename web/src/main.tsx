import { createRoot } from 'react-dom/client'
import App from './App.tsx'
import { initTheme } from './ds'

initTheme()
createRoot(document.getElementById('root')!).render(<App />)
