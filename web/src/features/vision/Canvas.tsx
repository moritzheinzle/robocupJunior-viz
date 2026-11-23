import '@xyflow/react/dist/base.css'
import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  ReactFlowProvider,
  useReactFlow,
  type Connection,
  type Edge,
  type EdgeChange,
  type Node,
  type NodeChange,
} from '@xyflow/react'
import { useEffect, useMemo, useRef, useState } from 'react'
import { useEditor } from './api'
import { canvasApi, useCanvasUi } from './canvasUi'
import { canConnect, FlowCache, NODE_TYPE, parseHandle, parseLinkFlowId, parseNodeFlowId, toFlow } from './model'
import { NodeView } from './NodeView'
import s from './Vision.module.css'

const nodeTypes = { [NODE_TYPE]: NodeView }

function Flow() {
  const rf = useReactFlow()
  const graph = useEditor((e) => e.graph)
  const selection = useEditor((e) => e.selection)
  const edgeSel = useCanvasUi((u) => u.edgeSel)
  const cache = useRef(new FlowCache())
  const wrap = useRef<HTMLDivElement>(null)
  const pointer = useRef<{ x: number; y: number } | null>(null)
  const [dims, setDims] = useState<ReadonlyMap<string, { width: number; height: number }>>(new Map())

  const flow = useMemo(
    () => toFlow(graph, cache.current, { selected: new Set(selection), selectedLinks: new Set(edgeSel), measured: dims }),
    [graph, selection, edgeSel, dims],
  )

  // frame the graph once every node has been measured (the `fitView` prop runs before that and zooms out too far)
  const fitted = useRef(false)
  useEffect(() => {
    if (fitted.current || graph.nodes.length === 0 || dims.size < graph.nodes.length) return
    fitted.current = true
    requestAnimationFrame(() => void rf.fitView({ padding: 0.1, maxZoom: 1 }))
  }, [dims, graph.nodes.length, rf])

  useEffect(() => {
    canvasApi.fit = () => void rf.fitView({ padding: 0.1, duration: 160, maxZoom: 1 })
    canvasApi.center = () => {
      const r = wrap.current?.getBoundingClientRect()
      const p = rf.screenToFlowPosition({ x: (r?.left ?? 0) + (r?.width ?? 0) / 2, y: (r?.top ?? 0) + (r?.height ?? 0) / 2 })
      return [p.x - 80, p.y - 30]
    }
    canvasApi.lastPointer = () => {
      const p = pointer.current
      if (!p) return null
      const f = rf.screenToFlowPosition(p)
      return [f.x, f.y]
    }
    return () => {
      canvasApi.fit = () => {}
      canvasApi.center = () => [0, 0]
      canvasApi.lastPointer = () => null
    }
  }, [rf])

  const onNodesChange = (changes: NodeChange[]) => {
    const ed = useEditor.getState()
    const moved: Record<number, [number, number]> = {}
    let sel: Set<number> | null = null
    let newDims: Map<string, { width: number; height: number }> | null = null
    for (const c of changes) {
      if (c.type === 'position' && c.position) moved[parseNodeFlowId(c.id)] = [c.position.x, c.position.y]
      else if (c.type === 'select') {
        sel ??= new Set(ed.selection)
        const id = parseNodeFlowId(c.id)
        if (c.selected) sel.add(id)
        else sel.delete(id)
      } else if (c.type === 'dimensions' && c.dimensions) {
        const cur = dims.get(c.id)
        if (!cur || cur.width !== c.dimensions.width || cur.height !== c.dimensions.height) {
          newDims ??= new Map(dims)
          newDims.set(c.id, { width: c.dimensions.width, height: c.dimensions.height })
        }
      }
    }
    if (newDims) setDims(newDims)
    if (Object.keys(moved).length) ed.move(moved)
    if (sel) {
      const ids = [...sel]
      ed.select(ids)
      if (useCanvasUi.getState().autoInspect) {
        if (ids.length === 1) ed.setInspect(ids[0])
        else if (ids.length === 0) ed.setInspect(null)
      }
    }
  }

  const onEdgesChange = (changes: EdgeChange[]) => {
    const ui = useCanvasUi.getState()
    let sel: Set<number> | null = null
    for (const c of changes) {
      if (c.type !== 'select') continue
      sel ??= new Set(ui.edgeSel)
      const id = parseLinkFlowId(c.id)
      if (c.selected) sel.add(id)
      else sel.delete(id)
    }
    if (sel) ui.setEdgeSel([...sel])
  }

  const link = (c: Connection) => {
    try {
      return [parseNodeFlowId(c.source), parseHandle(c.sourceHandle, 'out'), parseNodeFlowId(c.target), parseHandle(c.targetHandle, 'in')] as const
    } catch {
      return null
    }
  }

  return (
    <div
      ref={wrap}
      className={s.flowWrap}
      data-testid="vision-canvas"
      onPointerMove={(e) => (pointer.current = { x: e.clientX, y: e.clientY })}
      onPointerLeave={() => (pointer.current = null)}
      onDoubleClick={(e) => {
        if (!(e.target as HTMLElement).classList.contains('react-flow__pane')) return
        const p = rf.screenToFlowPosition({ x: e.clientX, y: e.clientY })
        useCanvasUi.getState().setPicker(true, [p.x, p.y])
      }}
    >
      <ReactFlow
        className={s.flow}
        nodes={flow.nodes as Node[]}
        edges={flow.edges as Edge[]}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={(c) => {
          const l = link(c)
          if (l) useEditor.getState().connect(...l)
        }}
        isValidConnection={(c) => {
          const l = link(c as Connection)
          return !!l && canConnect(useEditor.getState().graph, ...l)
        }}
        onPaneClick={() => {
          useEditor.getState().select([])
          useCanvasUi.getState().setEdgeSel([])
        }}
        deleteKeyCode={null}
        zoomOnDoubleClick={false}
        multiSelectionKeyCode={['Shift', 'Meta', 'Control']}
        minZoom={0.2}
        maxZoom={2}
        connectionRadius={24}
        proOptions={{ hideAttribution: false }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="var(--border-strong)" />
        <Controls showInteractive={false} position="bottom-left" />
      </ReactFlow>
    </div>
  )
}

export function Canvas({ tabId }: { tabId: string }) {
  // a new tab remounts the flow, so `fitView` frames its nodes
  return (
    <ReactFlowProvider key={tabId}>
      <Flow />
    </ReactFlowProvider>
  )
}
