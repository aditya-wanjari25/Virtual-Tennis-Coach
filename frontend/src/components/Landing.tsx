import {
  Activity,
  ArrowRight,
  Camera,
  Check,
  ChevronDown,
  Eye,
  ListOrdered,
  MessageCircle,
  PlayCircle,
  Ruler,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react'
import type { ReactNode } from 'react'
import type { Hand } from '../api'
import { UploadZone } from './UploadZone'
import { Card, Eyebrow } from './ui'
import { btn } from './styles'

interface LandingProps {
  onFileSelected: (file: File, hand: Hand) => void
  uploading: boolean
  uploadError: string | null
}

/** Marketing page with the upload card in the hero, so the primary action is
 *  above the fold rather than behind a "Get started" click. Every claim here
 *  describes what the pipeline actually does -- no invented stats. */
export function Landing({ onFileSelected, uploading, uploadError }: LandingProps) {
  return (
    <>
      <Hero onFileSelected={onFileSelected} uploading={uploading} uploadError={uploadError} />
      <StatStrip />
      <HowItWorks />
      <Evidence />
      <Features />
      <Faq />
      <CtaBand />
    </>
  )
}

function Hero({ onFileSelected, uploading, uploadError }: LandingProps) {
  return (
    <section className="relative overflow-hidden">
      {/* Faint court lines behind the hero: tennis, without a stock photo. */}
      <svg
        aria-hidden
        className="pointer-events-none absolute -right-40 top-0 hidden h-[640px] w-[900px] text-line lg:block"
        viewBox="0 0 900 640"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
      >
        <rect x="120" y="40" width="660" height="560" rx="2" />
        <line x1="200" y1="40" x2="200" y2="600" />
        <line x1="700" y1="40" x2="700" y2="600" />
        <line x1="200" y1="250" x2="700" y2="250" />
        <line x1="450" y1="250" x2="450" y2="600" />
      </svg>

      <div className="relative mx-auto grid max-w-6xl items-center gap-12 px-5 pb-20 pt-12 sm:px-8 sm:pt-16 lg:grid-cols-[1.1fr_1fr] lg:gap-16 lg:pb-28 lg:pt-24">
        <div className="animate-rise">
          <span className="inline-flex items-center gap-2 rounded-full border border-line bg-surface px-3 py-1 text-xs font-medium text-fg-muted shadow-card">
            <span className="h-2 w-2 rounded-full bg-ball ring-2 ring-accent/30" />
            AI coaching for forehands and backhands
          </span>

          <h1 className="mt-6 text-[40px] font-bold leading-[1.04] tracking-[-0.03em] text-fg sm:text-6xl lg:text-[68px]">
            Your groundstrokes, <span className="text-accent">measured.</span>
          </h1>

          <p className="mt-6 max-w-xl text-lg leading-relaxed text-fg-muted">
            Upload a short clip filmed from behind the baseline. We track your body frame by frame,
            watch every swing, and tell you the one to three things worth fixing first.
          </p>

          <ul className="mt-8 flex flex-col gap-3 text-[15px] text-fg">
            {['No account or sign-up', 'Swing-by-swing breakdown with video', 'Follow-up questions answered from your clip'].map(
              (t) => (
                <li key={t} className="flex items-center gap-3">
                  <span className="flex h-5 w-5 items-center justify-center rounded-full bg-accent-soft text-accent">
                    <Check className="h-3.5 w-3.5" strokeWidth={3} />
                  </span>
                  {t}
                </li>
              ),
            )}
          </ul>
        </div>

        <div id="upload" className="animate-rise [animation-delay:80ms]">
          <Card className="p-5 shadow-float sm:p-7">
            <div className="mb-5 flex items-center justify-between">
              <div>
                <h2 className="text-lg font-semibold tracking-tight text-fg">Analyze your swing</h2>
                <p className="mt-0.5 text-sm text-fg-muted">Five to fifteen seconds is plenty.</p>
              </div>
            </div>
            <UploadZone onFileSelected={onFileSelected} uploading={uploading} error={uploadError} />
            <div className="mt-5 grid grid-cols-3 gap-2 border-t border-line pt-5 text-center text-xs text-fg-muted">
              <Tip icon={<Camera className="h-4 w-4" />} label="Behind the baseline" />
              <Tip icon={<Eye className="h-4 w-4" />} label="Full body in frame" />
              <Tip icon={<ListOrdered className="h-4 w-4" />} label="3–4 groundstrokes" />
            </div>
          </Card>
        </div>
      </div>
    </section>
  )
}

function Tip({ icon, label }: { icon: ReactNode; label: string }) {
  return (
    <div className="flex flex-col items-center gap-1.5">
      <span className="text-accent">{icon}</span>
      {label}
    </div>
  )
}

function StatStrip() {
  const stats = [
    { value: '33', label: 'body points tracked in every frame' },
    { value: '6', label: 'swing mechanics measured per stroke' },
    { value: '2', label: 'independent sources of evidence' },
    { value: '1–3', label: 'priorities, not a laundry list' },
  ]
  return (
    <section className="border-y border-line bg-subtle">
      <dl className="mx-auto grid max-w-6xl grid-cols-2 gap-x-6 gap-y-8 px-5 py-12 sm:px-8 lg:grid-cols-4">
        {stats.map((s) => (
          <div key={s.label}>
            <dt className="sr-only">{s.label}</dt>
            <dd className="tnum text-4xl font-bold tracking-tight text-fg">{s.value}</dd>
            <dd className="mt-1.5 text-sm text-fg-muted">{s.label}</dd>
          </div>
        ))}
      </dl>
    </section>
  )
}

function SectionIntro({ eyebrow, title, body }: { eyebrow: string; title: string; body?: string }) {
  return (
    <div className="max-w-2xl">
      <Eyebrow>{eyebrow}</Eyebrow>
      <h2 className="mt-3 text-3xl font-bold tracking-[-0.02em] text-fg sm:text-[40px] sm:leading-[1.1]">{title}</h2>
      {body && <p className="mt-4 text-lg leading-relaxed text-fg-muted">{body}</p>}
    </div>
  )
}

function HowItWorks() {
  const steps = [
    {
      icon: <Camera className="h-5 w-5" />,
      title: 'Film from behind the baseline',
      body: 'Prop your phone up behind you with your whole body in frame. Portrait is fine. Hit three or four forehands or backhands.',
    },
    {
      icon: <Upload className="h-5 w-5" />,
      title: 'Upload the clip',
      body: 'Drop in the video. Analysis runs in three visible stages — tracking, watching, coaching — usually in about a minute.',
    },
    {
      icon: <MessageCircle className="h-5 w-5" />,
      title: 'Read it, then ask',
      body: 'Get prioritized feedback with drills, step through each swing on the video, and ask follow-up questions.',
    },
  ]
  return (
    <section id="how-it-works" className="mx-auto max-w-6xl px-5 py-24 sm:px-8">
      <SectionIntro eyebrow="How it works" title="From phone video to a plan, in three steps." />
      <ol className="mt-14 grid gap-6 md:grid-cols-3">
        {steps.map((s, i) => (
          <li key={s.title} className="relative rounded-2xl border border-line bg-surface p-7">
            <div className="flex items-center justify-between">
              <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent-soft text-accent">
                {s.icon}
              </span>
              <span className="tnum text-sm font-semibold text-fg-faint">0{i + 1}</span>
            </div>
            <h3 className="mt-6 text-lg font-semibold tracking-tight text-fg">{s.title}</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-fg-muted">{s.body}</p>
          </li>
        ))}
      </ol>
    </section>
  )
}

function Evidence() {
  const measured = [
    'Shoulder turn in the backswing',
    'Hip–shoulder separation at contact',
    'Stance width',
    'Arm extension at contact',
    'Swing size',
    'Follow-through height',
  ]
  const observed = [
    'Knee bend and how loaded you are',
    'Balance through the shot',
    'Contact point and spacing to the ball',
    'Preparation and split-step timing',
    'Recovery between shots',
  ]
  return (
    <section id="what-we-measure" className="border-y border-line bg-subtle">
      <div className="mx-auto max-w-6xl px-5 py-24 sm:px-8">
        <SectionIntro
          eyebrow="What we measure"
          title="Two kinds of evidence, so the advice holds up."
          body="Numbers come from pose tracking, which is repeatable. What numbers can't capture comes from an AI review of the video. The feedback is checked against both before you see it."
        />

        <div className="mt-14 grid gap-6 lg:grid-cols-2">
          <EvidenceCard
            icon={<Ruler className="h-5 w-5" />}
            title="Measured"
            source="Pose tracking · every frame"
            body="Deterministic mechanics, normalized to your body size so clips filmed at different distances compare fairly."
            items={measured}
          />
          <EvidenceCard
            icon={<Eye className="h-5 w-5" />}
            title="Observed"
            source="AI video review · every swing"
            body="The things that only show up in motion or depth, which a 2D skeleton can't measure honestly."
            items={observed}
          />
        </div>
      </div>
    </section>
  )
}

function EvidenceCard(props: { icon: ReactNode; title: string; source: string; body: string; items: string[] }) {
  return (
    <Card className="p-7 sm:p-9">
      <div className="flex items-center gap-3">
        <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-accent text-accent-fg">
          {props.icon}
        </span>
        <div>
          <h3 className="text-xl font-semibold tracking-tight text-fg">{props.title}</h3>
          <p className="text-sm text-fg-muted">{props.source}</p>
        </div>
      </div>
      <p className="mt-5 text-[15px] leading-relaxed text-fg-muted">{props.body}</p>
      <ul className="mt-6 divide-y divide-line border-t border-line">
        {props.items.map((item) => (
          <li key={item} className="flex items-center gap-3 py-3 text-[15px] text-fg">
            <Check className="h-4 w-4 shrink-0 text-accent" strokeWidth={2.5} />
            {item}
          </li>
        ))}
      </ul>
    </Card>
  )
}

function Features() {
  const features = [
    {
      icon: <ListOrdered className="h-5 w-5" />,
      title: 'Prioritized, not exhaustive',
      body: 'One to three points, each with what was noticed, why it matters, and a drill or cue to fix it.',
    },
    {
      icon: <PlayCircle className="h-5 w-5" />,
      title: 'Swing-by-swing playback',
      body: 'Your clip with a marker at every contact. Jump to any swing and see exactly what was observed.',
    },
    {
      icon: <Activity className="h-5 w-5" />,
      title: 'Compared against yourself',
      body: 'Each swing is placed against your others in the same clip, so you can see which reps broke down.',
    },
    {
      icon: <MessageCircle className="h-5 w-5" />,
      title: 'Ask follow-up questions',
      body: 'The coach can look up any swing’s numbers, or re-watch a specific swing to answer you.',
    },
    {
      icon: <ShieldCheck className="h-5 w-5" />,
      title: 'Checked before it ships',
      body: 'Every piece of feedback is reviewed against its own evidence, and rewritten if it overreaches.',
    },
    {
      icon: <Trash2 className="h-5 w-5" />,
      title: 'Videos don’t stick around',
      body: 'Clips are kept only so the coach can re-watch them, then deleted automatically after seven days.',
    },
  ]
  return (
    <section className="mx-auto max-w-6xl px-5 py-24 sm:px-8">
      <SectionIntro eyebrow="What you get" title="Feedback you can act on at your next hit." />
      <div className="mt-14 grid gap-x-10 gap-y-12 sm:grid-cols-2 lg:grid-cols-3">
        {features.map((f) => (
          <div key={f.title}>
            <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-line bg-surface text-accent shadow-card">
              {f.icon}
            </span>
            <h3 className="mt-5 text-lg font-semibold tracking-tight text-fg">{f.title}</h3>
            <p className="mt-2 text-[15px] leading-relaxed text-fg-muted">{f.body}</p>
          </div>
        ))}
      </div>
    </section>
  )
}

const FAQS = [
  {
    q: 'How should I film?',
    a: 'From behind the baseline, looking towards the net, with your whole body in frame for every swing. A phone propped against the fence works. Five to fifteen seconds with three or four groundstrokes is plenty.',
  },
  {
    q: 'Does it work for serves or volleys?',
    a: 'Not yet. The analysis is built for forehand and backhand groundstrokes. Other strokes will either be skipped or measured misleadingly.',
  },
  {
    q: 'I’m left-handed. Will it work?',
    a: 'Yes. Choose “Left-handed” on the upload card. Your movement is mirrored before it’s measured, so it’s analyzed exactly as carefully as a right-hander’s, and the coach talks about your actual sides.',
  },
  {
    q: 'Why are the swing bars relative instead of real numbers?',
    a: 'From a single camera behind you, rotation angles are 2D projections. How a quantity changes across your swings is meaningful; the absolute degree value isn’t. So each bar shows where that swing sits within your own range.',
  },
  {
    q: 'What happens to my video?',
    a: 'It’s stored so the coach can re-watch a specific swing when you ask about it, and deleted automatically after seven days.',
  },
  {
    q: 'Is this a replacement for a coach?',
    a: 'No. It’s a second pair of eyes between lessons. It won’t answer injury questions; for pain or injury, see a qualified professional.',
  },
]

function Faq() {
  return (
    <section id="faq" className="border-t border-line">
      <div className="mx-auto grid max-w-6xl gap-12 px-5 py-24 sm:px-8 lg:grid-cols-[1fr_1.6fr]">
        <SectionIntro eyebrow="FAQ" title="Questions, answered." />
        <div className="divide-y divide-line border-y border-line">
          {FAQS.map((f) => (
            <details key={f.q} className="group py-5 [&_summary::-webkit-details-marker]:hidden">
              <summary className="flex cursor-pointer list-none items-center justify-between gap-4 text-left text-[17px] font-semibold text-fg">
                {f.q}
                <ChevronDown className="h-5 w-5 shrink-0 text-fg-muted transition-transform group-open:rotate-180" />
              </summary>
              <p className="mt-3 pr-9 text-[15px] leading-relaxed text-fg-muted">{f.a}</p>
            </details>
          ))}
        </div>
      </div>
    </section>
  )
}

function CtaBand() {
  return (
    <section className="px-5 pb-24 sm:px-8">
      <div className="relative mx-auto max-w-6xl overflow-hidden rounded-3xl bg-inverse px-8 py-16 text-center sm:px-16 sm:py-20">
        <div
          aria-hidden
          className="pointer-events-none absolute -top-32 left-1/2 h-64 w-[640px] -translate-x-1/2 rounded-full bg-accent opacity-30 blur-3xl"
        />
        <h2 className="relative text-3xl font-bold tracking-[-0.02em] text-inverse-fg sm:text-[44px] sm:leading-[1.1]">
          See what your swing is really doing.
        </h2>
        <p className="relative mx-auto mt-4 max-w-lg text-lg text-inverse-fg/70">
          Film a few groundstrokes at your next session and upload them here.
        </p>
        <a href="#upload" className={`${btn.inverse} ${btn.lg} relative mt-9`}>
          Analyze a swing
          <ArrowRight className="h-5 w-5" />
        </a>
      </div>
    </section>
  )
}
