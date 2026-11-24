import { lazy, Suspense } from 'react'
import { Route, Switch } from 'wouter'
import { useAuth } from '../features/auth/authStore'
import { LoginScreen } from '../features/auth/LoginScreen'
import { Providers } from './providers'
import { Shell } from './Shell'

const Gallery = lazy(() => import('../ds/Gallery').then((m) => ({ default: m.Gallery })))

function AppRoutes() {
  const status = useAuth((a) => a.status)
  if (status === 'unknown') return null
  if (status === 'locked') return <LoginScreen />
  return (
    <Switch>
      <Route path="/__ds">
        <Suspense fallback={null}>
          <Gallery />
        </Suspense>
      </Route>
      <Route component={Shell} />
    </Switch>
  )
}

export default function App() {
  return (
    <Providers>
      <AppRoutes />
    </Providers>
  )
}
