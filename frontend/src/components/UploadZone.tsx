import { AlertCircle, UploadCloud } from 'lucide-react'
import { useRef, useState } from 'react'
import { LIMITS, type Hand } from '../api'
import { Spinner } from './ui'
import { btn } from './styles'

interface UploadZoneProps {
  onFileSelected: (file: File, hand: Hand) => void
  uploading?: boolean
  /** Server-side rejection of the last upload, shown in place. */
  error?: string | null
}

// Mirrors the server's ALLOWED_SUFFIXES, so the file picker offers exactly what
// the backend will accept rather than everything the OS calls a video.
const ACCEPT = '.mp4,.mov,.webm,.avi,.mpeg,.mpg,.3gp'

/** Read a video's duration in the browser, or null if we can't.
 *
 *  Fails open on purpose. Browsers can't decode every container the server
 *  accepts -- Chrome frequently can't read HEVC, which is exactly what iPhones
 *  record by default -- and a pre-check that blocks footage the server would
 *  have processed happily is worse than no pre-check at all. null means
 *  "couldn't tell, let the server decide".
 */
function readDuration(file: File): Promise<number | null> {
  return new Promise((resolve) => {
    const url = URL.createObjectURL(file)
    const video = document.createElement('video')
    let settled = false

    const done = (value: number | null) => {
      if (settled) return
      settled = true
      URL.revokeObjectURL(url)
      resolve(value)
    }

    // Don't let a container the browser half-understands hang the picker.
    const timer = window.setTimeout(() => done(null), 5000)
    const finish = (value: number | null) => {
      window.clearTimeout(timer)
      done(value)
    }

    video.preload = 'metadata'
    video.onloadedmetadata = () => finish(Number.isFinite(video.duration) ? video.duration : null)
    video.onerror = () => finish(null)
    video.src = url
  })
}

// Remembered across visits: a player's hand doesn't change between uploads, and
// silently reverting a left-hander to "right" would quietly wreck their analysis.
const HAND_KEY = 'vtc.hand'

function storedHand(): Hand {
  try {
    return localStorage.getItem(HAND_KEY) === 'left' ? 'left' : 'right'
  } catch {
    return 'right' // storage blocked (private mode, strict settings)
  }
}

export function UploadZone({ onFileSelected, uploading, error }: UploadZoneProps) {
  const [hand, setHandState] = useState<Hand>(storedHand)
  const [isDragging, setIsDragging] = useState(false)
  const [rejection, setRejection] = useState<string | null>(null)
  const [checking, setChecking] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)

  // Catches the two rejections worth catching before an upload rather than
  // after one. The server re-checks everything (and checks codec, resolution
  // and frame count besides) -- this only saves the user a pointless wait.
  async function handleFiles(files: FileList | null) {
    const file = files?.[0]
    if (!file) return

    setRejection(null)

    const maxBytes = LIMITS.maxUploadMB * 1024 * 1024
    if (file.size > maxBytes) {
      const mb = Math.round(file.size / (1024 * 1024))
      setRejection(
        `That file is ${mb} MB — the limit is ${LIMITS.maxUploadMB} MB. A few seconds of footage is all we need.`,
      )
      return
    }

    setChecking(true)
    const duration = await readDuration(file)
    setChecking(false)

    if (duration !== null && duration > LIMITS.maxDurationS) {
      setRejection(
        `That clip is ${Math.round(duration)}s long — the limit is ${LIMITS.maxDurationS}s. Trim it to the few swings you want looked at.`,
      )
      return
    }

    onFileSelected(file, hand)
  }

  function setHand(next: Hand) {
    setHandState(next)
    try {
      localStorage.setItem(HAND_KEY, next)
    } catch {
      // Not remembered, but still used for this upload.
    }
  }

  const busy = uploading || checking
  const message = rejection ?? error

  return (
    <div className="flex flex-col gap-4">
      {/* Asked before the file, because it changes how the video is measured. */}
      <div className="flex items-center justify-between gap-3">
        <span id="hand-label" className="text-sm font-medium text-fg">
          I play
        </span>
        <div role="radiogroup" aria-labelledby="hand-label" className="flex gap-1 rounded-full bg-subtle p-1">
          {(['right', 'left'] as const).map((h) => (
            <button
              key={h}
              type="button"
              role="radio"
              aria-checked={hand === h}
              disabled={busy}
              onClick={() => setHand(h)}
              className={`rounded-full px-3.5 py-1.5 text-sm font-medium transition-colors disabled:opacity-50
                ${hand === h ? 'bg-surface text-fg shadow-card' : 'text-fg-muted hover:text-fg'}`}
            >
              {h === 'right' ? 'Right-handed' : 'Left-handed'}
            </button>
          ))}
        </div>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault()
          if (!busy) setIsDragging(true)
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault()
          setIsDragging(false)
          if (!busy) handleFiles(e.dataTransfer.files)
        }}
        onClick={() => !busy && inputRef.current?.click()}
        role="button"
        aria-label="Upload a swing video"
        tabIndex={busy ? -1 : 0}
        onKeyDown={(e) => {
          if (!busy && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault()
            inputRef.current?.click()
          }
        }}
        className={`flex flex-col items-center rounded-xl border-2 border-dashed px-5 py-10 text-center transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent
          ${busy ? 'cursor-wait border-line' : 'cursor-pointer'}
          ${isDragging ? 'border-accent bg-accent-soft' : busy ? '' : 'border-line-strong hover:border-accent hover:bg-subtle'}`}
      >
        <span
          className={`flex h-12 w-12 items-center justify-center rounded-full transition-colors
            ${isDragging ? 'bg-accent text-accent-fg' : 'bg-accent-soft text-accent'}`}
        >
          {busy ? <Spinner className="h-5 w-5" /> : <UploadCloud className="h-6 w-6" strokeWidth={1.75} />}
        </span>

        <p className="mt-4 text-base font-semibold text-fg">
          {uploading ? 'Uploading your video…' : checking ? 'Checking your clip…' : isDragging ? 'Drop to upload' : 'Drag a video here'}
        </p>
        <p className="mt-1 text-sm text-fg-muted">
          MP4, MOV or WebM · up to {LIMITS.maxDurationS}s · {LIMITS.maxUploadMB} MB
        </p>

        {!busy && (
          <span className={`${btn.primary} ${btn.md} mt-6 w-full max-w-xs`}>Choose a video</span>
        )}

        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          className="hidden"
          disabled={busy}
          onChange={(e) => {
            handleFiles(e.target.files)
            // Reset so picking the same file again after an error still fires.
            e.target.value = ''
          }}
        />
      </div>

      {message && (
        <div role="alert" className="flex items-start gap-2.5 rounded-xl bg-danger-soft px-4 py-3 text-sm text-danger">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{message}</span>
        </div>
      )}
    </div>
  )
}
