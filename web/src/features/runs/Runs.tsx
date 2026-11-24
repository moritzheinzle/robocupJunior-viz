import { lazy, Suspense } from 'react'
import { Route, Switch } from 'wouter'
import { Compare } from './Compare'
import { RunDetail } from './RunDetail'
import { RunsList } from './RunsList'
export { RunsCommands } from './commands'

const Benchmark = lazy(() => import('../benchmark/Benchmark').then((m) => ({ default: m.Benchmark })))

export function Runs() {
  return (
    <Switch>
      <Route path="/runs/benchmark">
        <Suspense fallback={null}>
          <Benchmark />
        </Suspense>
      </Route>
      <Route path="/runs/compare" component={Compare} />
      <Route path="/runs/:id">{(p: { id: string }) => <RunDetail key={p.id} id={p.id} />}</Route>
      <Route component={RunsList} />
    </Switch>
  )
}
