import { cn } from "@/lib/utils"

/**
 * Bhishma's mark: an abstract drawn bow.
 *
 * Deliberately geometric and original — no borrowed logo, no imitation of
 * another assistant's branding.
 */
export function BhishmaMark({ className }: { className?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      aria-hidden="true"
      className={cn("size-5", className)}
    >
      <path
        d="M7.5 3.2A10.4 10.4 0 0 1 7.5 20.8"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
      />
      <path
        d="M7.5 3.2 7.5 20.8"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
        opacity="0.45"
      />
      <path
        d="M7.5 12h9.8m0 0-3-3m3 3-3 3"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  )
}

export function BhishmaWordmark({ className }: { className?: string }) {
  return (
    <span className={cn("flex items-center gap-2 font-semibold tracking-tight", className)}>
      <BhishmaMark className="size-5 text-primary" />
      Bhishma
    </span>
  )
}
