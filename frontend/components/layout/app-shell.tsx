"use client"

/**
 * The persistent application frame: sidebar plus the current page.
 *
 * Living in a layout means the sidebar is not remounted on navigation, and
 * chat state is not thrown away when the URL changes after the first message.
 */

import { createContext, useCallback, useContext, useMemo, useState, type ReactNode } from "react"
import { Sheet, SheetContent, SheetTitle } from "@/components/ui/sheet"
import { Sidebar } from "@/components/sidebar/sidebar"
import { ConversationsProvider } from "@/hooks/use-conversations"

interface ShellState {
  openSidebar: () => void
  closeSidebar: () => void
}

const ShellContext = createContext<ShellState | null>(null)

/** Lets a page header open the mobile drawer without prop-drilling. */
export function useShell(): ShellState {
  return (
    useContext(ShellContext) ?? {
      openSidebar: () => {},
      closeSidebar: () => {},
    }
  )
}

export function AppShell({ children }: { children: ReactNode }) {
  const [mobileOpen, setMobileOpen] = useState(false)

  const openSidebar = useCallback(() => setMobileOpen(true), [])
  const closeSidebar = useCallback(() => setMobileOpen(false), [])
  const value = useMemo(() => ({ openSidebar, closeSidebar }), [openSidebar, closeSidebar])

  return (
    <ConversationsProvider>
      <ShellContext.Provider value={value}>
        <div className="flex h-dvh w-full overflow-hidden bg-background">
          {/* Desktop: a fixed-width column that never grows with its content. */}
          <div className="hidden w-[272px] shrink-0 border-r border-sidebar-border bg-sidebar md:block">
            <Sidebar />
          </div>

          {/* Mobile and tablet: the same sidebar, as a drawer. */}
          <Sheet open={mobileOpen} onOpenChange={setMobileOpen}>
            <SheetContent
              side="left"
              showCloseButton={false}
              className="w-[280px] bg-sidebar p-0 md:hidden"
            >
              <SheetTitle className="sr-only">Navigation</SheetTitle>
              <Sidebar onNavigate={closeSidebar} />
            </SheetContent>
          </Sheet>

          {/* min-w-0 is what stops a long code block widening the whole page. */}
          <div className="flex min-w-0 flex-1 flex-col">{children}</div>
        </div>
      </ShellContext.Provider>
    </ConversationsProvider>
  )
}
