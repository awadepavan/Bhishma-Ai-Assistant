"use client"

import { ThemeProvider as NextThemeProvider } from "next-themes"
import type { ReactNode } from "react"

/**
 * Light / dark / system, persisted to localStorage by next-themes.
 *
 * `disableTransitionOnChange` stops every colour on the page animating at once
 * when the theme flips, which reads as a glitch rather than a transition.
 */
export function ThemeProvider({ children }: { children: ReactNode }) {
  return (
    <NextThemeProvider
      attribute="class"
      defaultTheme="system"
      enableSystem
      disableTransitionOnChange
      storageKey="bhishma-theme"
    >
      {children}
    </NextThemeProvider>
  )
}
