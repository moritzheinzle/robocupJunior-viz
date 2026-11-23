import { describe, expect, it } from 'vitest'
import type { Graph } from './model'
import { applyModelToGraph, buildDeployRequest, findGraphModelPath } from './pipelineBridge'

describe('pipelineBridge', () => {
  it('updates an existing onnx_classifier node without losing other nodes or links', () => {
    const graph: Graph = {
      nodes: [
        { id: 1, op: 'source', pos: [0, 0], params: {}, inputs: [], outputs: [{ id: 10, name: 'Out', kind: 'out', pin_type: 'image' }] },
        {
          id: 2,
          op: 'onnx_classifier',
          pos: [200, 100],
          params: { onnx_path: 'models/old.onnx', conf_thresh: 0.7 },
          inputs: [{ id: 11, name: 'ROI', kind: 'in', pin_type: 'image' }],
          outputs: [{ id: 12, name: 'Annotated', kind: 'out', pin_type: 'image' }],
        },
        { id: 3, op: 'output', pos: [400, 0], params: {}, inputs: [{ id: 13, name: 'In', kind: 'in', pin_type: 'image' }], outputs: [] },
      ],
      links: [
        { id: 20, src_node: 1, src_pin: 10, dst_node: 2, dst_pin: 11 },
        { id: 21, src_node: 2, src_pin: 12, dst_node: 3, dst_pin: 13 },
      ],
    }

    const res = applyModelToGraph(graph, 'runs/r1/artifacts/model.onnx')
    expect(res.created).toBe(false)
    expect(res.nodeId).toBe(2)
    expect(res.graph.nodes[1].params.onnx_path).toBe('runs/r1/artifacts/model.onnx')
    expect(res.graph.nodes[1].params.conf_thresh).toBe(0.7)
    expect(res.graph.nodes.map((n) => n.id)).toEqual([1, 2, 3])
    expect(res.graph.links).toEqual(graph.links)
  })

  it('creates a new onnx_classifier node and wires from roi_crop when missing', () => {
    const graph: Graph = {
      nodes: [
        { id: 1, op: 'source', pos: [0, 0], params: {}, inputs: [], outputs: [{ id: 10, name: 'Out', kind: 'out', pin_type: 'image' }] },
        { id: 2, op: 'roi_crop', pos: [200, 100], params: { size: 32 }, inputs: [{ id: 11, name: 'In', kind: 'in', pin_type: 'image' }], outputs: [{ id: 12, name: 'ROI', kind: 'out', pin_type: 'image' }] },
      ],
      links: [{ id: 20, src_node: 1, src_pin: 10, dst_node: 2, dst_pin: 11 }],
    }

    const res = applyModelToGraph(graph, 'runs/r2/artifacts/model.onnx')
    expect(res.created).toBe(true)
    const created = res.graph.nodes.find((n) => n.id === res.nodeId)!
    expect(created.op).toBe('onnx_classifier')
    expect(created.params.onnx_path).toBe('runs/r2/artifacts/model.onnx')
    expect(res.graph.links).toHaveLength(2)
    expect(res.graph.links[1]).toMatchObject({ src_node: 2, src_pin: 12, dst_node: res.nodeId })
    expect(findGraphModelPath(res.graph)).toBe('runs/r2/artifacts/model.onnx')
  })

  it('builds DeployRequest with targets, model, and tab', () => {
    expect(buildDeployRequest({ targets: ['model', 'vision'], model: 'run:r1', tab: 'tab-1' })).toEqual({
      targets: ['model', 'vision'],
      model: 'run:r1',
      tab: 'tab-1',
    })
  })
})
