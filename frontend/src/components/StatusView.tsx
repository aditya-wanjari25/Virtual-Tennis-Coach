import { AlertTriangle, RotateCcw } from 'lucide-react'
import type { Job } from '../api'
import { ProcessingView } from './ProcessingView'
import { ResultsView } from './ResultsView'
import { Card } from './ui'
import { btn } from './styles'

export function StatusView({ job, fileName, onReset }: { job: Job; fileName: string | null; onReset: () => void }) {
  if (job.status === 'pending' || job.status === 'processing') {
    return <ProcessingView stage={job.stage} fileName={fileName} />
  }

  if (job.status === 'error') {
    return (
      <ErrorPanel
        title="We couldn't analyze this one"
        detail={job.error}
        // Only for the error it explains. Timeouts and interrupted runs carry
        // their own advice in job.error, and this hint would contradict them.
        hint={
          job.error?.startsWith('No swings detected')
            ? 'Check that your whole body is in frame and the camera is behind the baseline.'
            : undefined
        }
        onReset={onReset}
      />
    )
  }

  return <ResultsView job={job} fileName={fileName} />
}

export function ErrorPanel({
  title,
  detail,
  hint,
  onReset,
}: {
  title: string
  detail?: string | null
  hint?: string
  onReset: () => void
}) {
  return (
    <div className="mx-auto max-w-xl animate-rise">
      <Card className="p-6 text-center sm:p-10">
        <span className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-danger-soft text-danger">
          <AlertTriangle className="h-6 w-6" />
        </span>
        <h1 className="mt-5 text-2xl font-bold tracking-tight text-fg">{title}</h1>
        {detail && <p className="mt-3 text-[15px] leading-relaxed text-fg-muted">{detail}</p>}
        {hint && (
          <p className="mt-4 rounded-xl bg-subtle px-4 py-3 text-left text-sm leading-relaxed text-fg-muted">{hint}</p>
        )}
        <button onClick={onReset} className={`${btn.primary} ${btn.md} mt-7`}>
          <RotateCcw className="h-4 w-4" />
          Try another video
        </button>
      </Card>
    </div>
  )
}
