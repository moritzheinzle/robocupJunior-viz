import { useEffect } from 'react'
import { create } from 'zustand'
import { socket } from './socket'

type Reducer = (prev: unknown, data: unknown) => unknown

interface TopicStore {
  data: Record<string, unknown>
}

/** Latest value per topic (after the topic's reducer, if any). Components read through `useTopic` selectors. */
export const useTopicStore = create<TopicStore>(() => ({ data: {} }))

const reducers = new Map<string, Reducer>()
const refs = new Map<string, { count: number; off: () => void }>()

/**
 * Define how pushes of a topic fold into state (e.g. `jobs`: snapshot + job.updated deltas). Without a reducer
 * the latest push wins. Call at module load; there is one reducer per topic.
 */
export function defineTopic<T, S = T>(name: string, reduce: (prev: S | undefined, data: T) => S): void {
  reducers.set(name, reduce as Reducer)
}

function retain(name: string): () => void {
  let r = refs.get(name)
  if (!r) {
    const off = socket.subscribeTopic(name, (data) => {
      const reduce = reducers.get(name)
      useTopicStore.setState((s) => ({ data: { ...s.data, [name]: reduce ? reduce(s.data[name], data) : data } }))
    })
    r = { count: 0, off }
    refs.set(name, r)
  }
  r.count++
  return () => {
    const cur = refs.get(name)
    if (!cur || --cur.count > 0) return
    cur.off()
    refs.delete(name)
  }
}

/** Subscribe to a server topic while the component is mounted and return its latest (reduced) value. */
export function useTopic<S = unknown>(name: string): S | undefined
export function useTopic<S, R>(name: string, select: (v: S | undefined) => R): R
export function useTopic(name: string, select?: (v: unknown) => unknown): unknown {
  useEffect(() => retain(name), [name])
  return useTopicStore((s) => (select ? select(s.data[name]) : s.data[name]))
}
