/** Shared visual primitives. Class strings rather than wrapper components for
 *  buttons, because they get applied to <button>, <a> and <label> alike. */

const btnBase =
  'inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-full font-semibold transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:pointer-events-none disabled:opacity-40'

export const btn = {
  primary: `${btnBase} bg-accent text-accent-fg hover:bg-accent-hover`,
  secondary: `${btnBase} border border-line-strong bg-surface text-fg hover:bg-subtle`,
  ghost: `${btnBase} text-fg-muted hover:bg-subtle hover:text-fg`,
  inverse: `${btnBase} bg-inverse-fg text-inverse hover:opacity-90`,
  sm: 'h-9 px-4 text-sm',
  md: 'h-11 px-5 text-sm',
  lg: 'h-14 px-7 text-base',
}
