"use client"

import { useEffect } from "react"
import { Button } from "@/components/ui/button"

/**
 * Scoped to the app routes, so a rendering failure in one page — a malformed
 * Markdown table, say — replaces that page and leaves the sidebar, navigation
 * and theme intact rather than blanking the application.
 *
 * The error's message is deliberately not shown: it is a JavaScript error, not
 * something a user can act on, and it can contain internals.
 */
export default function AppError({
  error,
  reset,
}: {
  error: Error & { digest?: string }
  reset: () => void
}) {
  useEffect(() => {
    if (process.env.NODE_ENV === "development") {
      console.error("[bhishma] render error:", error)
    }
  }, [error])

  return (
    <div className="flex flex-1 items-center justify-center px-6 py-10">
      <div className="max-w-sm text-center">
        <h2 className="text-base font-semibold">Something went wrong here.</h2>
        <p className="mt-1.5 text-sm text-muted-foreground">
          The rest of Bhishma is still working. Try loading this page again.
        </p>
        <Button variant="outline" className="mt-5" onClick={reset}>
          Try again
        </Button>
      </div>
    </div>
  )
}
