import { Check, Eye, PenLine, ScanLine } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Stage } from '../api'
import { Card, Spinner } from './ui'

/** Ordered so we can tell which steps are already behind us. The copy says what
 *  each step actually does -- a long wait is more tolerable when it's legible. */
const STEPS: { id: Stage; label: string; detail: string; icon: ReactNode }[] = [
  {
    id: 'tracking',
    label: 'Tracking your body',
    detail: 'Finding 33 joint positions in every frame and locating each swing',
    icon: <ScanLine className="h-4 w-4" />,
  },
  {
    id: 'watching',
    label: 'Watching your swings',
    detail: 'Looking at balance, footwork, spacing and timing',
    icon: <Eye className="h-4 w-4" />,
  },
  {
    id: 'coaching',
    label: 'Writing your feedback',
    detail: 'Working out what matters most, then checking it against the evidence',
    icon: <PenLine className="h-4 w-4" />,
  },
]

export function ProcessingView({ stage, fileName }: { stage: Stage | null; fileName: string | null }) {
  // Before the first stage lands, treat it as step one rather than showing
  // nothing -- the upload has finished, so work really is underway.
  const activeIndex = Math.max(0, STEPS.findIndex((s) => s.id === stage))

  return (
    <div className="mx-auto max-w-xl animate-rise">
      <Card className="overflow-hidden">
        <div className="relative h-1 overflow-hidden bg-subtle">
          <div className="animate-sweep absolute inset-y-0 w-1/3 bg-gradient-to-r from-transparent via-accent to-transparent" />
        </div>

        <div className="p-6 sm:p-9">
          <p className="text-sm font-medium text-accent">
            Step {activeIndex + 1} of {STEPS.length}
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-fg">Analyzing your swing</h1>
          {fileName && <p className="mt-1 truncate text-sm text-fg-muted">{fileName}</p>}

          <ol className="mt-8 flex flex-col">
            {STEPS.map((step, i) => {
              const done = i < activeIndex
              const active = i === activeIndex
              const last = i === STEPS.length - 1
              return (
                <li key={step.id} className="relative flex gap-4 pb-7 last:pb-0">
                  {/* Connector between step markers. */}
                  {!last && (
                    <span
                      aria-hidden
                      className={`absolute left-[17px] top-10 h-[calc(100%-2.75rem)] w-0.5 rounded-full transition-colors duration-500 ${
                        done ? 'bg-accent' : 'bg-line'
                      }`}
                    />
                  )}
                  <span
                    className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full border transition-colors duration-500
                      ${done ? 'border-accent bg-accent text-accent-fg' : ''}
                      ${active ? 'border-accent bg-accent-soft text-accent' : ''}
                      ${!done && !active ? 'border-line bg-surface text-fg-faint' : ''}`}
                  >
                    {done ? <Check className="h-4 w-4" strokeWidth={3} /> : active ? <Spinner /> : step.icon}
                  </span>
                  <div className="min-w-0 pt-1.5">
                    <p
                      className={`text-[15px] font-semibold transition-colors duration-500 ${
                        active || done ? 'text-fg' : 'text-fg-faint'
                      }`}
                    >
                      {step.label}
                    </p>
                    <p className={`mt-0.5 text-sm leading-relaxed ${active ? 'text-fg-muted' : 'text-fg-faint'}`}>
                      {done ? 'Done' : step.detail}
                    </p>
                  </div>
                </li>
              )
            })}
          </ol>
        </div>

        <div className="border-t border-line bg-subtle px-6 py-4 text-sm text-fg-muted sm:px-9">
          Usually takes about a minute. This page updates on its own, and you can bookmark it to come back.
        </div>
      </Card>
    </div>
  )
}
