"use client"

import { useCallback, useEffect, useRef, useState } from "react"

/** Copy to clipboard with a short-lived "Copied" acknowledgement. */
export function useCopy(resetAfterMs = 2000) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)

  useEffect(() => () => {
    if (timer.current) clearTimeout(timer.current)
  }, [])

  const copy = useCallback(
    async (text: string) => {
      try {
        await navigator.clipboard.writeText(text)
        setCopied(true)
        if (timer.current) clearTimeout(timer.current)
        timer.current = setTimeout(() => setCopied(false), resetAfterMs)
      } catch {
        // Clipboard access can be denied; failing silently is better than an
        // error dialog for a convenience action.
        setCopied(false)
      }
    },
    [resetAfterMs]
  )

  return { copied, copy }
}
