"use client"

import { useEffect, useState } from "react"
import { CheckCircle2, RefreshCw, XCircle } from "lucide-react"
import { PageHeader } from "@/components/layout/page-header"
import { ThemeToggle } from "@/components/theme-toggle"
import { Button } from "@/components/ui/button"
import { BhishmaMark } from "@/components/brand"
import { getHealth } from "@/lib/api"

type ConnectionState = "checking" | "connected" | "unavailable"

/**
 * Deliberately short.
 *
 * There is no model picker, no temperature, no provider selection: those are
 * server-side policy, and surfacing them would turn a personal assistant into
 * an engineering dashboard.
 */
export function SettingsView() {
  return (
    <>
      <PageHeader title="Settings" />
      <div className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto w-full max-w-2xl space-y-10 px-4 py-6 sm:px-6">
          <Section title="Appearance" description="Bhishma follows your system theme by default.">
            <ThemeToggle />
          </Section>

          <Section
            title="Connection"
            description="Bhishma's interface talks only to your own backend."
          >
            <ConnectionStatus />
          </Section>

          <Section
            title="Memory"
            description="How Bhishma remembers things between conversations."
          >
            <div className="space-y-2 text-sm text-muted-foreground">
              <p>
                Bhishma keeps two separate things: your profile, which holds basic
                stable details, and memories, which are facts it learns as you talk.
              </p>
              <p>
                You can ask it to remember or forget something in any conversation, and
                review everything it has saved on the Memories page. Deleting a
                conversation removes its messages but keeps what was learned from it.
              </p>
            </div>
          </Section>

          <Section title="About" description="">
            <div className="flex items-start gap-3 rounded-xl border border-border bg-card p-4">
              <BhishmaMark className="mt-0.5 size-5 shrink-0 text-primary" />
              <div className="text-sm">
                <p className="font-medium">Bhishma</p>
                <p className="mt-1 text-muted-foreground">
                  A private personal AI assistant with long-term memory. Your
                  conversations and memories are stored by your own backend, and this
                  interface never holds any provider credentials.
                </p>
              </div>
            </div>
          </Section>
        </div>
      </div>
    </>
  )
}

function Section({
  title,
  description,
  children,
}: {
  title: string
  description: string
  children: React.ReactNode
}) {
  return (
    <section>
      <h2 className="text-sm font-semibold">{title}</h2>
      {description && <p className="mt-1 text-sm text-muted-foreground">{description}</p>}
      <div className="mt-3">{children}</div>
    </section>
  )
}

/**
 * Checked when this page opens, and on demand.
 *
 * Not polled on a timer: a heartbeat every second would be constant traffic in
 * exchange for a label almost nobody is watching.
 */
function ConnectionStatus() {
  const [state, setState] = useState<ConnectionState>("checking")
  const [version, setVersion] = useState<string | null>(null)
  const [checkToken, setCheckToken] = useState(0)

  // Checked inside the effect, and re-run through `checkToken` when the user
  // asks. No timer: a heartbeat every second would be constant traffic for a
  // label almost nobody is watching.
  useEffect(() => {
    const controller = new AbortController()
    let cancelled = false

    async function run() {
      try {
        const health = await getHealth(controller.signal)
        if (cancelled) return
        setVersion(health.version)
        setState("connected")
      } catch {
        if (!cancelled) setState("unavailable")
      }
    }

    void run()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [checkToken])

  return (
    <div className="flex items-center justify-between gap-3 rounded-xl border border-border bg-card px-4 py-3">
      <div className="flex items-center gap-2.5 text-sm">
        {state === "connected" && (
          <>
            <CheckCircle2 className="size-4 text-primary" aria-hidden="true" />
            <span>
              Connected
              {version && (
                <span className="ml-1.5 text-muted-foreground">API {version}</span>
              )}
            </span>
          </>
        )}
        {state === "unavailable" && (
          <>
            <XCircle className="size-4 text-destructive" aria-hidden="true" />
            <span>Backend unavailable</span>
          </>
        )}
        {state === "checking" && <span className="text-muted-foreground">Checking…</span>}
      </div>

      <Button
        variant="ghost"
        size="sm"
        className="gap-1.5"
        onClick={() => {
          setState("checking")
          setCheckToken((token) => token + 1)
        }}
        disabled={state === "checking"}
      >
        <RefreshCw aria-hidden="true" />
        Check
      </Button>
    </div>
  )
}
