"use client"

import { useCallback, useEffect, useRef, useState } from "react"

/** Within this many pixels of the bottom still counts as "reading the end". */
const BOTTOM_THRESHOLD = 64

/**
 * Follows new content only while the user is already at the bottom.
 *
 * Scrolling up during a long answer is a deliberate act — reading something
 * earlier — and yanking the view back down would fight the user. Once they
 * return to the bottom, following resumes.
 */
export function useAutoScroll<T extends HTMLElement>(dependency: unknown) {
  const containerRef = useRef<T | null>(null)
  const [atBottom, setAtBottom] = useState(true)
  const stickRef = useRef(true)

  const scrollToBottom = useCallback((behavior: ScrollBehavior = "smooth") => {
    const container = containerRef.current
    if (!container) return
    container.scrollTo({ top: container.scrollHeight, behavior })
    stickRef.current = true
    setAtBottom(true)
  }, [])

  const handleScroll = useCallback(() => {
    const container = containerRef.current
    if (!container) return
    const distance =
      container.scrollHeight - container.scrollTop - container.clientHeight
    const isAtBottom = distance <= BOTTOM_THRESHOLD
    stickRef.current = isAtBottom
    setAtBottom(isAtBottom)
  }, [])

  useEffect(() => {
    if (!stickRef.current) return
    const container = containerRef.current
    if (!container) return
    // "auto" rather than "smooth": during streaming a smooth scroll per delta
    // never finishes before the next one starts, which reads as stutter.
    container.scrollTo({ top: container.scrollHeight, behavior: "auto" })
  }, [dependency])

  return { containerRef, atBottom, scrollToBottom, handleScroll }
}
