import { useMemo } from 'react'
import spec from '../api/openapi.json'

/** What the server's OpenAPI schema says about one settings field (ranges, step, unit, enum labels). */
export interface FieldSpec {
  kind: 'number' | 'integer' | 'boolean' | 'enum' | 'string'
  title: string
  default?: unknown
  min?: number
  max?: number
  /** Slider/number step: `step` from the schema, else 1 for integers, else a hundredth of the range. */
  step: number
  unit?: string
  /** Enum values in schema order with their display labels (`enum_labels`, else the raw value). */
  options?: { value: string; label: string }[]
  /** Enum values are numbers on the wire (an integer with `enum_labels`, or a numeric `enum`): convert the picked string back. */
  numeric?: boolean
}

type Node = Record<string, unknown>
const schemas = (spec as unknown as { components: { schemas: Record<string, Node> } }).components.schemas

function deref(node: Node | undefined): Node | undefined {
  if (!node) return undefined
  const ref = node.$ref as string | undefined
  if (!ref) return node
  const target = deref(schemas[ref.split('/').pop()!])
  // sibling keys of a $ref (default, enum_labels, ...) override the target
  const siblings = { ...node }
  delete siblings.$ref
  return { ...target, ...siblings }
}

/** Walk a dotted settings path (`arena.lighting.lights.0.intensity`) through the OpenAPI schema. */
export function resolveField(path: string, root = 'AppSettings'): FieldSpec | undefined {
  let node: Node | undefined = schemas[root]
  for (const seg of path.split('.')) {
    node = deref(node)
    if (!node) return undefined
    if (/^\d+$/.test(seg)) node = node.items as Node | undefined
    else node = (node.properties as Record<string, Node> | undefined)?.[seg]
  }
  node = deref(node)
  if (!node) return undefined
  const type = node.type as string | undefined
  const labels = node.enum_labels as Record<string, string> | undefined
  const rawEnum = node.enum as (string | number)[] | undefined
  const numeric = type === 'integer' && (rawEnum != null || labels != null)
  // an integer with `enum_labels` but no `enum` (e.g. a preset index) is an enum of its label keys
  const enumVals = rawEnum?.map(String) ?? (numeric && labels ? Object.keys(labels).sort((a, b) => Number(a) - Number(b)) : undefined)
  const min = node.minimum as number | undefined
  const max = node.maximum as number | undefined
  const kind: FieldSpec['kind'] = enumVals
    ? 'enum'
    : type === 'boolean'
      ? 'boolean'
      : type === 'integer'
        ? 'integer'
        : type === 'number'
          ? 'number'
          : 'string'
  const given = node.step as number | undefined
  const step = given ?? (kind === 'integer' ? 1 : min != null && max != null ? (max - min) / 100 : 0.01)
  return {
    kind,
    title: (node.title as string | undefined) ?? path.split('.').pop()!,
    default: node.default,
    min,
    max,
    step,
    unit: node.unit as string | undefined,
    options: enumVals?.map((v) => ({ value: v, label: labels?.[v] ?? v })),
    numeric: numeric || undefined,
  }
}

/** Schema-derived metadata of a settings path; undefined when the path is unknown. */
export function useSchemaField(path: string): FieldSpec | undefined {
  return useMemo(() => resolveField(path), [path])
}
