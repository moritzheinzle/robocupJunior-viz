import { Ban, CircleAlert, GitCompareArrows, History, LoaderCircle, RotateCcw, Trash2, X } from 'lucide-react'
import { useEffect } from 'react'
import { Route, Switch } from 'wouter'
import { navigate } from 'wouter/use-browser-location'
import { api } from '../../api/client'
import { toast } from '../../ds'
import { registerCommands, type Command } from '../../lib/commands'
import { Compare } from './Compare'
import { RunDetail } from './RunDetail'
import { RunsList } from './RunsList'
import { compareHref, filtersToSearch, NO_FILTERS } from './model'
import { useRunsUi } from './store'

const onDetail = () => /^\/runs\/(?!compare$)[^/]+$/.test(location.pathname)

/** Palette commands (group "Runs"), mounted once in the shell. Kind filters follow the kinds seen so far. */
export function RunsCommands(): null {
  const kinds = useRunsUi((s) => s.kinds)
  const kindKey = kinds.join('\u0000')
  useEffect(() => {
    const ui = useRunsUi.getState
    const cmds: Command[] = [
      { id: 'runs.go', title: 'Go to Runs list', group: 'Runs', icon: <History />, run: () => navigate(`/runs${ui().listSearch}`) },
      {
        id: 'runs.latest',
        title: 'Open latest run',
        group: 'Runs',
        icon: <History />,
        run: () =>
          void api.GET('/api/runs/page', { params: { query: { limit: 1 } } }).then(({ data }) => (data?.items[0] ? navigate(`/runs/${encodeURIComponent(data.items[0].id)}`) : toast('No runs yet'))),
      },
      { id: 'runs.compareSel', title: 'Compare ticked runs', group: 'Runs', icon: <GitCompareArrows />, when: () => ui().selected.length >= 2, run: () => navigate(compareHref({ ids: ui().selected })) },
      { id: 'runs.clearSel', title: 'Clear ticked runs', group: 'Runs', icon: <X />, when: () => ui().selected.length > 0, run: () => ui().setSelected([]) },
      { id: 'runs.reset', title: 'Reset run filters', group: 'Runs', icon: <RotateCcw />, run: () => navigate(`/runs${filtersToSearch(NO_FILTERS)}`) },
      { id: 'runs.failed', title: 'Show failed runs', group: 'Runs', icon: <CircleAlert />, keywords: ['filter', 'status'], run: () => navigate('/runs?status=failed') },
      { id: 'runs.running', title: 'Show running runs', group: 'Runs', icon: <LoaderCircle />, keywords: ['filter', 'status', 'active'], run: () => navigate('/runs?status=running') },
      { id: 'runs.cancelled', title: 'Show cancelled runs', group: 'Runs', icon: <Ban />, keywords: ['filter', 'status'], run: () => navigate('/runs?status=cancelled') },
      { id: 'runs.delete', title: 'Delete this run', group: 'Runs', icon: <Trash2 />, when: onDetail, run: () => useRunsUi.setState((s) => ({ deleteTick: s.deleteTick + 1 })) },
      ...kinds.map((k): Command => ({ id: `runs.kind.${k}`, title: `Show ${k} runs`, group: 'Runs', icon: <History />, keywords: ['filter', 'kind'], run: () => navigate(`/runs?kind=${encodeURIComponent(k)}`) })),
    ]
    return registerCommands(cmds)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [kindKey])
  return null
}


export function Runs() {
  return (
    <Switch>
      <Route path="/runs/compare" component={Compare} />
      <Route path="/runs/:id">{(p: { id: string }) => <RunDetail key={p.id} id={p.id} />}</Route>
      <Route component={RunsList} />
    </Switch>
  )
}
