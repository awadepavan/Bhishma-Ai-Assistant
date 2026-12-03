import { AppShell } from "@/components/layout/app-shell"

/**
 * Wraps every in-app route in the persistent shell.
 *
 * A route group, so the URLs stay `/chat`, `/memories` and so on, while the
 * 404 page outside the group renders without the sidebar.
 */
export default function AppLayout({ children }: { children: React.ReactNode }) {
  return <AppShell>{children}</AppShell>
}
