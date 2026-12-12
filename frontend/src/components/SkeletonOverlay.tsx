import { useEffect, useRef, type RefObject } from 'react'
import type { Hand, PoseTrack } from '../api'

/** Optic yellow, not the theme accent: this is drawn on footage, which looks
 *  the same in light and dark mode, and the deep green disappears on a court. */
const RACKET_ARM = '#d4f04c'
const BODY = 'rgba(255, 255, 255, 0.9)'
const OUTLINE = 'rgba(0, 0, 0, 0.45)'

const BONES: [string, string][] = [
  ['left_shoulder', 'right_shoulder'],
  ['left_hip', 'right_hip'],
  ['left_shoulder', 'left_hip'],
  ['right_shoulder', 'right_hip'],
  ['left_shoulder', 'left_elbow'],
  ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'],
  ['right_elbow', 'right_wrist'],
  ['left_hip', 'left_knee'],
  ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'],
  ['right_knee', 'right_ankle'],
]

type Point = [number, number]

/** Draws the tracked pose over a <video>, in step with whatever frame it is
 *  showing -- playing, paused or mid-scrub.
 *
 *  The canvas covers the whole video element, but the picture inside it is
 *  letterboxed (object-contain), so every point goes through the same fit the
 *  browser applied to the video: scale to the smaller ratio, then centre. */
export function SkeletonOverlay({
  videoRef,
  track,
  hand,
  visible,
}: {
  videoRef: RefObject<HTMLVideoElement | null>
  track: PoseTrack
  hand: Hand
  visible: boolean
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const video = videoRef.current
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!video || !canvas || !ctx) return

    const clear = () => ctx.clearRect(0, 0, canvas.width, canvas.height)
    if (!visible) {
      clear()
      return
    }

    const slot = new Map(track.joints.map((name, i) => [name, i]))
    const racketArm = new Set([`${hand}_shoulder`, `${hand}_elbow`, `${hand}_wrist`])
    // A frame further than this from the playhead is a gap in tracking, not
    // a near miss: hide the skeleton rather than freeze a stale pose on screen.
    const tolerance = 1.5 / (track.fps || 30)

    function draw(time: number) {
      if (!video || !canvas || !ctx) return
      const dpr = window.devicePixelRatio || 1
      const cw = canvas.clientWidth
      const ch = canvas.clientHeight
      if (canvas.width !== Math.round(cw * dpr) || canvas.height !== Math.round(ch * dpr)) {
        canvas.width = Math.round(cw * dpr)
        canvas.height = Math.round(ch * dpr)
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, cw, ch)

      const vw = video.videoWidth
      const vh = video.videoHeight
      if (!vw || !vh) return
      const i = nearestFrame(track.t, time)
      if (i < 0 || Math.abs(track.t[i] - time) > tolerance) return

      const scale = Math.min(cw / vw, ch / vh)
      const dw = vw * scale
      const dh = vh * scale
      const ox = (cw - dw) / 2
      const oy = (ch - dh) / 2
      const frame = track.xy[i]

      const point = (name: string): Point | null => {
        const k = slot.get(name)
        if (k === undefined) return null
        const x = frame[2 * k]
        const y = frame[2 * k + 1]
        return x == null || y == null ? null : [ox + x * dw, oy + y * dh]
      }

      // Sized to the picture, not the canvas, so a small inline player and
      // a wide desktop one both get lines that read as a skeleton.
      const width = Math.max(2, dh / 160)
      ctx.lineCap = 'round'

      const segments: { a: Point; b: Point; color: string }[] = []
      for (const [a, b] of BONES) {
        const pa = point(a)
        const pb = point(b)
        if (!pa || !pb) continue
        segments.push({ a: pa, b: pb, color: racketArm.has(a) && racketArm.has(b) ? RACKET_ARM : BODY })
      }
      // Neck: nose to the midpoint of the shoulders.
      const nose = point('nose')
      const ls = point('left_shoulder')
      const rs = point('right_shoulder')
      if (nose && ls && rs) {
        segments.push({ a: nose, b: [(ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2], color: BODY })
      }

      // Outline pass first, so lines stay legible on a white wall or a
      // bright court alike.
      for (const pass of ['outline', 'fill'] as const) {
        for (const { a, b, color } of segments) {
          ctx.beginPath()
          ctx.moveTo(a[0], a[1])
          ctx.lineTo(b[0], b[1])
          ctx.strokeStyle = pass === 'outline' ? OUTLINE : color
          ctx.lineWidth = pass === 'outline' ? width + 2 : width
          ctx.stroke()
        }
      }

      for (const name of track.joints) {
        const p = point(name)
        if (!p) continue
        ctx.beginPath()
        ctx.arc(p[0], p[1], width * (name === 'nose' ? 1.6 : 1.1), 0, Math.PI * 2)
        ctx.fillStyle = racketArm.has(name) ? RACKET_ARM : BODY
        ctx.strokeStyle = OUTLINE
        ctx.lineWidth = 1
        ctx.fill()
        ctx.stroke()
      }
    }

    // requestVideoFrameCallback fires once per frame the video actually
    // presents, with that frame's own timestamp -- so the skeleton is in step
    // with the picture, not with the display refresh. requestAnimationFrame +
    // currentTime is the fallback (older Firefox): close, but it can lead or
    // lag by a frame.
    let cancelled = false
    let handle = 0
    const hasVfc = 'requestVideoFrameCallback' in video
    const onVideoFrame = (_now: number, meta: VideoFrameCallbackMetadata) => {
      if (cancelled) return
      draw(meta.mediaTime)
      handle = video.requestVideoFrameCallback(onVideoFrame)
    }
    const onAnimationFrame = () => {
      if (cancelled) return
      draw(video.currentTime)
      handle = requestAnimationFrame(onAnimationFrame)
    }
    if (hasVfc) handle = video.requestVideoFrameCallback(onVideoFrame)
    else handle = requestAnimationFrame(onAnimationFrame)

    // Frame callbacks only fire when a new frame is shown. A resize, or the
    // toggle turning on while paused, needs a redraw of the current one.
    const redraw = () => draw(video.currentTime)
    const resize = new ResizeObserver(redraw)
    resize.observe(canvas)
    video.addEventListener('seeked', redraw)
    video.addEventListener('loadeddata', redraw)
    redraw()

    return () => {
      cancelled = true
      if (hasVfc) video.cancelVideoFrameCallback(handle)
      else cancelAnimationFrame(handle)
      resize.disconnect()
      video.removeEventListener('seeked', redraw)
      video.removeEventListener('loadeddata', redraw)
      clear()
    }
  }, [videoRef, track, hand, visible])

  // pointer-events-none: it sits on top of the native controls and must not
  // swallow their clicks.
  return <canvas ref={canvasRef} aria-hidden className="pointer-events-none absolute inset-0 h-full w-full" />
}

/** Index of the frame whose timestamp is closest to `time`; -1 if none. */
function nearestFrame(times: number[], time: number): number {
  if (times.length === 0) return -1
  let lo = 0
  let hi = times.length - 1
  while (lo < hi) {
    const mid = (lo + hi) >> 1
    if (times[mid] < time) lo = mid + 1
    else hi = mid
  }
  // lo is the first frame at or after `time`; the one before may be closer.
  if (lo > 0 && time - times[lo - 1] < times[lo] - time) return lo - 1
  return lo
}
