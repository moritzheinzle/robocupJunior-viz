import { createRoot } from 'react-dom/client'
import App from './app/App'
import { initTheme } from './ds'

initTheme()
createRoot(document.getElementById('root')!).render(<App />)
