import { EmptyState } from '../../ds'
import type { Section } from '../../app/routes'
import { DeployStatus } from '../pipeline/PipelineChips'

/** Stand-in screen for a section whose chunk has not landed yet. */
export function SectionPlaceholder({ section }: { section: Section }) {
  return (
    <EmptyState
      icon={section.icon}
      title={`${section.title}: coming next`}
      description={section.blurb}
      action={section.id === 'robot' ? <DeployStatus /> : undefined}
    />
  )
}
