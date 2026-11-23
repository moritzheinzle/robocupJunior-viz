import { api, type components } from '../../api/client'
import { toast } from '../../ds'
import { asGraph, type GNode, type Graph } from './model'

type DeployRequest = components['schemas']['DeployRequest']
type DeployTarget = DeployRequest['targets'][number]
type JobInfo = components['schemas']['JobInfo']

export interface ApplyModelResult {
  graph: Graph
  nodeId: number
  created: boolean
}

/**
 * Add or update an `onnx_classifier` node in `graph` without losing any existing nodes or links.
 * If one already exists, its `onnx_path` is updated in place; otherwise a new node is appended.
 */
export function applyModelToGraph(graph: Graph, onnxPath: string): ApplyModelResult {
  const existing = graph.nodes.find((n) => n.op === 'onnx_classifier')
  if (existing) {
    const nodes = graph.nodes.map((n) =>
      n.id === existing.id ? { ...n, params: { ...n.params, onnx_path: onnxPath } } : n,
    )
    return { graph: { ...graph, nodes }, nodeId: existing.id, created: false }
  }

  let nextId = Math.max(0, ...graph.nodes.map((n) => n.id), ...graph.links.map((l) => l.id)) + 1
  const nodeId = nextId++
  const inPin0 = nextId++
  const inPin1 = nextId++
  const outPin0 = nextId++
  const outPin1 = nextId++

  const maxX = graph.nodes.length ? Math.max(...graph.nodes.map((n) => n.pos[0])) : 400
  const avgY = graph.nodes.length ? Math.round(graph.nodes.reduce((a, n) => a + n.pos[1], 0) / graph.nodes.length) : 200

  const newNode: GNode = {
    id: nodeId,
    op: 'onnx_classifier',
    pos: [maxX + 220, avgY],
    params: {
      onnx_path: onnxPath,
      conf_thresh: 0.55,
      max_rois: 4,
      temporal_votes: 3,
      preprocess: 'auto',
    },
    inputs: [
      { id: inPin0, name: 'ROI', kind: 'in', pin_type: 'image' },
      { id: inPin1, name: 'Contours', kind: 'in', pin_type: 'contours' },
    ],
    outputs: [
      { id: outPin0, name: 'Annotated', kind: 'out', pin_type: 'image' },
      { id: outPin1, name: 'Label', kind: 'out', pin_type: 'text' },
    ],
  }

  const links = [...graph.links]
  const roiNode = graph.nodes.find((n) => n.op === 'roi_crop')
  if (roiNode && roiNode.outputs[0]) {
    links.push({
      id: nextId++,
      src_node: roiNode.id,
      src_pin: roiNode.outputs[0].id,
      dst_node: nodeId,
      dst_pin: inPin0,
    })
  }

  return { graph: { ...graph, nodes: [...graph.nodes, newNode], links }, nodeId, created: true }
}

/** Find the first `onnx_classifier` node's `onnx_path` in a graph, if any. */
export function findGraphModelPath(graph: Graph | null | undefined): string | null {
  if (!graph) return null
  for (const node of graph.nodes) {
    if (node.op === 'onnx_classifier') {
      const raw = node.params.onnx_path ?? node.params.model_path
      if (typeof raw === 'string' && raw.trim()) return raw.trim()
    }
  }
  return null
}

export function buildDeployRequest(opts: {
  targets: DeployTarget[]
  model?: string | null
  tab?: string | null
}): DeployRequest {
  return {
    targets: opts.targets,
    model: opts.model ?? null,
    tab: opts.tab ?? null,
  }
}

export async function useModelInActiveTab(runId: string): Promise<{
  ok: boolean
  tabId?: string
  nodeId?: number
  created?: boolean
  error?: string
}> {
  const { data: modelsData, error: modelsErr } = await api.GET('/api/tester/models')
  if (modelsErr || !modelsData) {
    return { ok: false, error: 'Could not list trained models' }
  }
  const match = modelsData.models.find((m) => m.run_id === runId || m.id === `run:${runId}`)
  const onnxPath = match?.path ?? `runs/${runId}/artifacts/model.onnx`

  const { data: tabsData, error: tabsErr } = await api.GET('/api/vision/tabs')
  if (tabsErr || !tabsData) {
    return { ok: false, error: 'Could not load Vision tabs' }
  }
  const tabId = tabsData.active || tabsData.tabs[0]?.id
  if (!tabId) {
    return { ok: false, error: 'No active Vision tab found' }
  }

  const { data: detail, error: getErr } = await api.GET('/api/vision/tabs/{tab_id}', {
    params: { path: { tab_id: tabId } },
  })
  if (getErr || !detail) {
    return { ok: false, error: `Could not load Vision tab ${tabId}` }
  }

  const applied = applyModelToGraph(asGraph(detail.graph), onnxPath)
  const { error: putErr } = await api.PUT('/api/vision/tabs/{tab_id}/graph', {
    params: { path: { tab_id: tabId } },
    body: { graph: applied.graph, base_rev: detail.rev },
  })
  if (putErr) {
    return { ok: false, error: 'Could not update Vision tab graph' }
  }
  return { ok: true, tabId, nodeId: applied.nodeId, created: applied.created }
}

export async function deployToRobot(opts: {
  targets: DeployTarget[]
  model?: string | null
  tab?: string | null
}): Promise<{ ok: boolean; job?: JobInfo; error?: string }> {
  const req = buildDeployRequest(opts)
  const { data, error, response } = await api.POST('/api/robot/deploy', { body: req })
  if (!response.ok || !data) {
    const rawDetail = (error as unknown as { detail?: unknown } | undefined)?.detail
    const detail = typeof rawDetail === 'string' ? rawDetail : undefined
    const msg =
      response.status === 409 && (!detail || /host|config/i.test(detail))
        ? detail || 'No robot host configured — set the CM5 host in the Robot section first.'
        : detail || `Deploy failed (${response.status})`
    toast.error(msg)
    return { ok: false, error: msg }
  }
  toast.success('Deploy started')
  return { ok: true, job: data }
}
