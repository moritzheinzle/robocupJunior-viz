import { lazy, Suspense } from 'react'
import { Route, Switch } from 'wouter'
import { Providers } from './providers'
import { Shell } from './Shell'

const Gallery = lazy(() => import('../ds/Gallery').then((m) => ({ default: m.Gallery })))

export default function App() {
  return (
    <Providers>
      <Switch>
        <Route path="/__ds">
          <Suspense fallback={null}>
            <Gallery />
          </Suspense>
        </Route>
        <Route component={Shell} />
      </Switch>
    </Providers>
  )
}
