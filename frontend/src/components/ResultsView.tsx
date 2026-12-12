import { useQuery } from '@tanstack/react-query'
import { Check, Eye, Link2, PersonStanding, Sparkles, Video } from 'lucide-react'
import { useRef, useState, type RefObject } from 'react'
import Markdown from 'react-markdown'
import { getPoseTrack, getSwings, videoUrl, type Hand, type Job, type Swing } from '../api'
import { ChatPanel } from './ChatPanel'
import { SkeletonOverlay } from './SkeletonOverlay'
import { Card, CardHeader } from './ui'
import { btn } from './styles'

const OBS_LABELS: Record<string, string> = {
  lower_body: 'Lower body',
  balance: 'Balance',
  timing_and_preparation: 'Timing & prep',
  spacing_to_ball: 'Spacing to ball',
  contact_point: 'Contact point',
  not_visible: "Couldn't see",
}

// Order matters: lead with what a coach looks at first.
const OBS_ORDER = ['lower_body', 'balance', 'contact_point', 'spacing_to_ball', 'timing_and_preparation', 'not_visible']

/** Results dashboard. Desktop: the video stays pinned on the left while the
 *  feedback, the selected swing's details and the chat scroll on the right, so
 *  you can watch a swing while reading about it. Mobile: one column. */
export function ResultsView({ job, fileName }: { job: Job; fileName: string | null }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [selected, setSelected] = useState(1)

  const { data: swings } = useQuery({
    queryKey: ['swings', job.id],
    queryFn: () => getSwings(job.id),
  })

  // Jump the video to a swing's contact, backing up slightly so you see the
  // approach rather than landing on the frame after impact.
  function seekTo(swing: Swing) {
    setSelected(swing.index)
    const v = videoRef.current
    if (!v) return
    v.currentTime = Math.max(0, swing.contact_time_s - 0.7)
    void v.play().catch(() => {}) // autoplay can be blocked; not worth surfacing
  }

  const current = swings?.find((s) => s.index === selected) ?? swings?.[0]

  return (
    <div className="animate-rise">
      <ResultsHeader job={job} fileName={fileName} />

      <div className="mt-8 grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="lg:sticky lg:top-24 lg:self-start">
          <VideoPanel jobId={job.id} hand={job.hand} swings={swings ?? []} selected={current?.index} onSelect={seekTo} videoRef={videoRef} />
        </div>

        <div className="flex min-w-0 flex-col gap-6">
          <FeedbackCard feedback={job.feedback} />
          {current && <SwingDetails swing={current} />}
          <ChatPanel jobId={job.id} />
        </div>
      </div>
    </div>
  )
}

function ResultsHeader({ job, fileName }: { job: Job; fileName: string | null }) {
  const [copied, setCopied] = useState(false)
  const created = new Date(job.created_at)

  async function copyLink() {
    try {
      await navigator.clipboard.writeText(window.location.href)
      setCopied(true)
      window.setTimeout(() => setCopied(false), 2000)
    } catch {
      // Clipboard can be unavailable (insecure context); the URL bar still works.
    }
  }

  return (
    <div className="flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
      <div className="min-w-0">
        <p className="text-sm font-medium text-fg-muted">
          Analysis
          <span className="mx-2 text-fg-faint">/</span>
          <span className="text-fg">{fileName ?? 'Your clip'}</span>
        </p>
        <h1 className="mt-2 text-3xl font-bold tracking-[-0.02em] text-fg sm:text-4xl">Your swing analysis</h1>
        <div className="mt-3 flex flex-wrap items-center gap-2 text-sm text-fg-muted">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-accent-soft px-2.5 py-0.5 font-medium text-accent">
            <Check className="h-3.5 w-3.5" strokeWidth={3} />
            Complete
          </span>
          {job.swing_count != null && (
            <span className="tnum">
              {job.swing_count} {job.swing_count === 1 ? 'swing' : 'swings'} analyzed
            </span>
          )}
          <span className="text-fg-faint">·</span>
          <span>{job.hand === 'left' ? 'Left-handed' : 'Right-handed'}</span>
          {!Number.isNaN(created.getTime()) && (
            <>
              <span className="text-fg-faint">·</span>
              <time dateTime={job.created_at}>
                {created.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })}
              </time>
            </>
          )}
        </div>
      </div>
      <button onClick={copyLink} className={`${btn.secondary} ${btn.sm}`}>
        {copied ? <Check className="h-4 w-4 text-accent" /> : <Link2 className="h-4 w-4" />}
        {copied ? 'Link copied' : 'Copy link'}
      </button>
    </div>
  )
}

function FeedbackCard({ feedback }: { feedback: string | null }) {
  return (
    <Card>
      <CardHeader
        icon={<Sparkles className="h-4 w-4" />}
        title="Coach's feedback"
        subtitle="Prioritized: start with the first point."
      />
      {/* Explicit prose overrides: the feedback is free-form markdown from the
          model, so the typography has to hold up whatever shape it takes. */}
      <div
        className="prose max-w-none px-5 py-6 sm:px-7
          prose-p:text-[15px] prose-p:leading-[1.75] prose-p:text-fg-muted
          prose-strong:font-semibold prose-strong:text-fg
          prose-headings:tracking-tight prose-headings:text-fg
          prose-h2:mt-8 prose-h2:text-lg prose-h3:text-base
          prose-li:text-[15px] prose-li:leading-relaxed prose-li:text-fg-muted prose-li:marker:text-accent
          prose-em:not-italic prose-em:text-accent
          prose-hr:border-line"
      >
        <Markdown>{feedback}</Markdown>
      </div>
    </Card>
  )
}

const SKELETON_KEY = 'vtc.skeleton'

function VideoPanel({
  jobId,
  hand,
  swings,
  selected,
  onSelect,
  videoRef,
}: {
  jobId: string
  hand: Hand
  swings: Swing[]
  selected: number | undefined
  onSelect: (swing: Swing) => void
  videoRef: RefObject<HTMLVideoElement | null>
}) {
  const [duration, setDuration] = useState(0)
  const [playhead, setPlayhead] = useState(0)
  const [showSkeleton, setShowSkeleton] = useState(() => localStorage.getItem(SKELETON_KEY) !== 'off')

  // Written once when the analysis finishes, so it never needs refetching.
  const { data: track } = useQuery({
    queryKey: ['pose', jobId],
    queryFn: () => getPoseTrack(jobId),
    staleTime: Infinity,
    retry: false,
  })

  function toggleSkeleton() {
    const next = !showSkeleton
    setShowSkeleton(next)
    localStorage.setItem(SKELETON_KEY, next ? 'on' : 'off')
  }

  return (
    <Card className="overflow-hidden">
      <CardHeader icon={<Video className="h-4 w-4" />} title="Your clip" subtitle="Pick a swing to jump to its contact." />

      <div className="p-4 sm:p-5">
        {/* Phone footage is portrait, so cap the height rather than letting a
            tall strip push everything else below the fold. */}
        <div className="relative overflow-hidden rounded-xl bg-black">
          <video
            ref={videoRef}
            src={videoUrl(jobId)}
            controls
            muted
            playsInline
            preload="metadata"
            // Props rather than addEventListener in an effect: the effect ran
            // on mount, before this element existed, so listeners never attached.
            onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
            onTimeUpdate={(e) => setPlayhead(e.currentTarget.currentTime)}
            // block: an inline <video> leaves a baseline gap under it, and
            // the overlay must cover exactly the video's box.
            className="mx-auto block max-h-[60vh] w-full object-contain lg:max-h-[calc(100vh-22rem)]"
          />
          {track && <SkeletonOverlay videoRef={videoRef} track={track} hand={hand} visible={showSkeleton} />}
        </div>

        {/* Only for analyses that kept their pose track (older ones didn't). */}
        {track && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <button
              onClick={toggleSkeleton}
              aria-pressed={showSkeleton}
              className={`${btn.sm} inline-flex items-center gap-2 rounded-full border font-medium transition-colors
                ${showSkeleton ? 'border-accent/40 bg-accent-soft text-accent' : 'border-line bg-surface text-fg-muted hover:text-fg'}`}
            >
              <PersonStanding className="h-4 w-4" />
              {showSkeleton ? 'Tracking on' : 'Show tracking'}
            </button>
            {showSkeleton && (
              <span className="flex items-center gap-1.5 text-xs text-fg-muted">
                <span className="h-2.5 w-2.5 rounded-full bg-ball ring-1 ring-black/20" />
                Racket arm · what the metrics measured
              </span>
            )}
          </div>
        )}

        {/* Contact markers. Sits under the video rather than overlaying the
            native controls, which would fight with them on mobile. */}
        {duration > 0 && swings.length > 0 && (
          <div className="relative mt-3 h-11">
            <div className="absolute inset-x-0 top-5 h-1 rounded-full bg-subtle" />
            <div
              className="absolute top-5 h-1 rounded-full bg-accent/40"
              style={{ width: `${Math.min(100, (playhead / duration) * 100)}%` }}
            />
            {swings.map((s) => {
              const isActive = s.index === selected
              return (
                <button
                  key={s.index}
                  onClick={() => onSelect(s)}
                  title={`Swing ${s.index} — contact at ${s.contact_time_s.toFixed(1)}s`}
                  aria-label={`Jump to swing ${s.index}`}
                  // 44px hit area (Apple's minimum) with a smaller visible dot.
                  className="absolute top-0 flex h-11 w-11 -translate-x-1/2 items-center justify-center"
                  style={{ left: `${(s.contact_time_s / duration) * 100}%` }}
                >
                  <span
                    className={`tnum flex h-6 w-6 items-center justify-center rounded-full border-2 text-[11px] font-semibold transition-all
                      ${
                        isActive
                          ? 'scale-110 border-accent bg-accent text-accent-fg'
                          : 'border-line-strong bg-surface text-fg-muted hover:border-accent hover:text-accent'
                      }`}
                  >
                    {s.index}
                  </span>
                </button>
              )
            })}
          </div>
        )}

        {/* Explicit selector. The markers above do the same thing, but numbered
            dots on a thin line aren't a discoverable control on their own. */}
        {swings.length > 0 && (
          <div role="tablist" aria-label="Swings" className="mt-3 flex gap-1 overflow-x-auto rounded-full bg-subtle p-1">
            {swings.map((s) => (
              <button
                key={s.index}
                role="tab"
                aria-selected={s.index === selected}
                onClick={() => onSelect(s)}
                className={`flex-1 whitespace-nowrap rounded-full px-3 py-1.5 text-sm font-medium transition-colors
                  ${s.index === selected ? 'bg-surface text-fg shadow-card' : 'text-fg-muted hover:text-fg'}`}
              >
                Swing {s.index}
              </button>
            ))}
          </div>
        )}
      </div>
    </Card>
  )
}

function SwingDetails({ swing }: { swing: Swing }) {
  const notes = OBS_ORDER.filter((k) => swing.observations[k]).map((k) => [k, swing.observations[k]] as const)
  const relative = Object.entries(swing.relative)

  return (
    <Card>
      <CardHeader
        icon={<Eye className="h-4 w-4" />}
        title={`Swing ${swing.index}`}
        subtitle={`Contact at ${swing.contact_time_s.toFixed(1)}s`}
      />

      <div className="grid gap-8 px-5 py-6 sm:px-7 md:grid-cols-[3fr_2fr]">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-fg-faint">What we saw</h3>
          <dl className="mt-3 divide-y divide-line">
            {notes.map(([key, text]) => (
              <div key={key} className="py-3 first:pt-0">
                <dt className="text-sm font-semibold text-fg">{OBS_LABELS[key] ?? key}</dt>
                <dd className="mt-1 text-sm leading-relaxed text-fg-muted">{text}</dd>
              </div>
            ))}
          </dl>
          {notes.length === 0 && <p className="mt-3 text-sm text-fg-muted">No visual notes recorded for this swing.</p>}
        </div>

        {relative.length > 0 && (
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-[0.08em] text-fg-faint">Vs your other swings</h3>
            <div className="mt-3 flex flex-col gap-4">
              {relative.map(([label, value]) => (
                <div key={label}>
                  <div className="mb-1.5 flex items-baseline justify-between gap-2">
                    <span className="text-sm text-fg">{label}</span>
                    <span className="text-xs font-medium text-fg-muted">
                      {value > 0.66 ? 'Most' : value < 0.34 ? 'Least' : 'Mid'}
                    </span>
                  </div>
                  <div className="h-2 overflow-hidden rounded-full bg-subtle">
                    <div
                      className="h-full rounded-full bg-accent transition-all duration-500"
                      style={{ width: `${Math.max(4, value * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-4 text-xs leading-relaxed text-fg-muted">
              Where this swing sits within your own range in this clip. Not a score.
            </p>
          </div>
        )}
      </div>
    </Card>
  )
}
