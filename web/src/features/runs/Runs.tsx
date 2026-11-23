import { Route, Switch } from 'wouter'
import { Compare } from './Compare'
import { RunDetail } from './RunDetail'
import { RunsList } from './RunsList'
export { RunsCommands } from './commands'




export function Runs() {
  return (
    <Switch>
      <Route path="/runs/compare" component={Compare} />
      <Route path="/runs/:id">{(p: { id: string }) => <RunDetail key={p.id} id={p.id} />}</Route>
      <Route component={RunsList} />
    </Switch>
  )
}
