import Link from "next/link"
import { BhishmaMark } from "@/components/brand"

export const metadata = { title: "Page not found" }

/** Outside the app shell, so a bad URL does not render an empty sidebar. */
export default function NotFound() {
  return (
    <main className="flex min-h-dvh flex-col items-center justify-center px-6 text-center">
      <BhishmaMark className="size-8 text-primary" />
      <h1 className="mt-4 text-lg font-semibold">This page doesn&apos;t exist.</h1>
      <p className="mt-1.5 text-sm text-muted-foreground">
        The link may be wrong, or the page may have moved.
      </p>
      <Link
        href="/chat"
        className="mt-6 inline-flex h-9 items-center rounded-lg bg-primary px-4 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/85 focus-visible:ring-3 focus-visible:ring-ring/50 focus-visible:outline-none"
      >
        Back to Bhishma
      </Link>
    </main>
  )
}
