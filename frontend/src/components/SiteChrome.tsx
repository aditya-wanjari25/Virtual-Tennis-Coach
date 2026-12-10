import { Plus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Logo } from './ui'
import { btn } from './styles'

const NAV_LINKS = [
  { href: '#how-it-works', label: 'How it works' },
  { href: '#what-we-measure', label: 'What we measure' },
  { href: '#faq', label: 'FAQ' },
]

const REPO_URL = 'https://github.com/aditya-wanjari25/Virtual-Tennis-Coach'

/** Sticky top bar. On the landing page it carries section links and a CTA that
 *  scrolls to the upload card; inside an analysis it offers a new one instead. */
export function Nav({ mode, onHome }: { mode: 'landing' | 'app'; onHome: () => void }) {
  const [scrolled, setScrolled] = useState(false)

  // Border only once content scrolls under the bar -- at the top of the page a
  // hairline across a white hero just looks like a stray rule.
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 8)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  return (
    <header
      className={`sticky top-0 z-40 border-b bg-canvas/85 backdrop-blur-md transition-colors ${
        scrolled ? 'border-line' : 'border-transparent'
      }`}
    >
      <div className="mx-auto flex h-16 max-w-6xl items-center justify-between gap-6 px-5 sm:px-8">
        <button onClick={onHome} className="rounded-lg focus-visible:outline-2 focus-visible:outline-accent">
          <Logo />
        </button>

        {mode === 'landing' ? (
          <>
            <nav className="hidden items-center gap-1 md:flex">
              {NAV_LINKS.map((l) => (
                <a key={l.href} href={l.href} className={`${btn.ghost} ${btn.sm} font-medium`}>
                  {l.label}
                </a>
              ))}
            </nav>
            {/* Hidden on phones: the upload card sits directly under the nav there. */}
            <a href="#upload" className={`${btn.primary} ${btn.sm} hidden sm:inline-flex`}>
              Analyze a swing
            </a>
          </>
        ) : (
          <button onClick={onHome} aria-label="New analysis" className={`${btn.secondary} ${btn.sm} max-sm:w-9 max-sm:px-0`}>
            <Plus className="h-4 w-4" />
            <span className="hidden sm:inline">New analysis</span>
          </button>
        )}
      </div>
    </header>
  )
}

export function Footer() {
  return (
    <footer className="border-t border-line bg-subtle">
      <div className="mx-auto max-w-6xl px-5 py-14 sm:px-8">
        <div className="grid gap-10 md:grid-cols-[2fr_1fr_1fr]">
          <div className="max-w-sm">
            <Logo />
            <p className="mt-4 text-sm leading-relaxed text-fg-muted">
              Measured feedback on your forehand and backhand, from a phone video filmed behind the
              baseline.
            </p>
          </div>

          <div>
            <h3 className="text-sm font-semibold text-fg">Product</h3>
            <ul className="mt-4 flex flex-col gap-3 text-sm text-fg-muted">
              {NAV_LINKS.map((l) => (
                <li key={l.href}>
                  {/* Root-relative so these also work from an analysis page. */}
                  <a href={`/${l.href}`} className="hover:text-fg">
                    {l.label}
                  </a>
                </li>
              ))}
            </ul>
          </div>

          <div>
            <h3 className="text-sm font-semibold text-fg">Project</h3>
            <ul className="mt-4 flex flex-col gap-3 text-sm text-fg-muted">
              <li>
                <a href={REPO_URL} target="_blank" rel="noreferrer" className="hover:text-fg">
                  Source on GitHub
                </a>
              </li>
              <li>
                <a href={`${REPO_URL}#how-it-works`} target="_blank" rel="noreferrer" className="hover:text-fg">
                  Architecture
                </a>
              </li>
            </ul>
          </div>
        </div>

        <div className="mt-12 flex flex-col gap-2 border-t border-line pt-6 text-xs text-fg-faint sm:flex-row sm:justify-between">
          <p>© {new Date().getFullYear()} Virtual Tennis Coach</p>
          <p>Training aid, not a substitute for a qualified coach or medical advice.</p>
        </div>
      </div>
    </footer>
  )
}
