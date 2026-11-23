import { Table, type Column } from '../../ds'
import type { PerClassRow } from './model'

const pct = (v: number) => (v * 100).toFixed(1)

const COLUMNS: Column<PerClassRow>[] = [
  { key: 'class', header: 'Class', cell: (r) => r.class, sortValue: (r) => r.class },
  { key: 'p', header: 'Precision %', align: 'right', mono: true, cell: (r) => pct(r.precision), sortValue: (r) => r.precision },
  { key: 'r', header: 'Recall %', align: 'right', mono: true, cell: (r) => pct(r.recall), sortValue: (r) => r.recall },
  { key: 'f1', header: 'F1 %', align: 'right', mono: true, cell: (r) => pct(r.f1), sortValue: (r) => r.f1 },
  { key: 'n', header: 'Support', align: 'right', mono: true, cell: (r) => r.support, sortValue: (r) => r.support },
]

export function PerClassTable({ rows }: { rows: PerClassRow[] }) {
  return <Table columns={COLUMNS} rows={rows} rowKey={(r) => r.class} aria-label="Per-class metrics" maxHeight={320} empty="No per-class metrics yet." />
}
