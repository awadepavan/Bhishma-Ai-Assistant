"use client"

import { AlertCircle, RefreshCw } from "lucide-react"
import { Button } from "@/components/ui/button"
import { BhishmaApiError, ERROR_CODES } from "@/lib/api"

/**
 * Copy for the failures a user can actually act on.
 *
 * The backend already returns a safe, human message for domain errors, so it
 * is shown as-is. These overrides exist only where the frontend knows
 * something extra: that the request never left the browser, or that retrying
 * cannot help until a quota resets.
 */
function describe(error: BhishmaApiError): { title: string; body: string } {
  if (error.isNetworkError) {
    return {
      title: "Can't connect to Bhishma's server.",
      body: "The backend may not be running. Check it and try again.",
    }
  }
  if (error.isQuotaError) {
    return {
      title: "Bhishma has reached the current usage limit.",
      body: "Try again once the quota resets, or change the model configured on the server. Retrying now won't help.",
    }
  }
  if (error.code === ERROR_CODES.streamInterrupted) {
    return {
      title: "The connection to Bhishma was interrupted.",
      body: "Part of the answer may be missing.",
    }
  }
  if (error.code === ERROR_CODES.rateLimited) {
    return { title: error.message, body: "Wait a moment before sending another message." }
  }
  return { title: error.message, body: "" }
}

export function ErrorNotice({
  error,
  onRetry,
}: {
  error: BhishmaApiError
  onRetry?: (() => void) | null
}) {
  const { title, body } = describe(error)

  return (
    <div
      role="alert"
      className="flex items-start gap-3 rounded-xl border border-destructive/30 bg-destructive/5 px-3.5 py-3 text-sm"
    >
      <AlertCircle className="mt-0.5 size-4 shrink-0 text-destructive" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <p className="font-medium text-foreground">{title}</p>
        {body && <p className="mt-0.5 text-muted-foreground">{body}</p>}
        {onRetry && (
          <Button variant="outline" size="sm" className="mt-2.5 gap-1.5" onClick={onRetry}>
            <RefreshCw aria-hidden="true" />
            Retry
          </Button>
        )}
      </div>
    </div>
  )
}
