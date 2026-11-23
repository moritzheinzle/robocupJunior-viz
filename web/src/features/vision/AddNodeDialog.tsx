import { Plus } from 'lucide-react'
import { useMemo } from 'react'
import { CommandPalette } from '../../ds'
import { useScope } from '../../lib/hotkeys'
import { useCatalog, useEditor } from './api'
import { canvasApi, useCanvasUi } from './canvasUi'
import { groupCatalog, type NodeInfo } from './model'

/** Drop a catalog node into the graph at the picker position, the pointer or the centre of the view. */
export function addCatalogNode(info: NodeInfo, at?: [number, number] | null): void {
  const pos = at ?? canvasApi.lastPointer() ?? canvasApi.center()
  useEditor.getState().addNode(info, pos)
}

/** `A` / double click: searchable catalog grouped by category (the node palette). */
export function AddNodeDialog() {
  const open = useCanvasUi((u) => u.pickerOpen)
  const at = useCanvasUi((u) => u.pickerAt)
  const { data: catalog } = useCatalog()
  useScope('dialog', open)
  const groups = useMemo(
    () =>
      groupCatalog(catalog ?? []).map((g) => ({
        heading: g.category,
        items: g.nodes.map((n) => ({
          id: n.op,
          title: n.label,
          keywords: [n.op, n.category, ...n.inputs.map((p) => p.pin_type), ...n.outputs.map((p) => p.pin_type)],
          icon: <Plus size={14} />,
          onSelect: () => {
            useCanvasUi.getState().setPicker(false)
            addCatalogNode(n, at)
          },
        })),
      })),
    [catalog, at],
  )
  return <CommandPalette open={open} onOpenChange={(o) => useCanvasUi.getState().setPicker(o)} groups={groups} placeholder="Add node…" />
}
