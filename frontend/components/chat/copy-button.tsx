"use client"

import { Check, Copy } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useCopy } from "@/hooks/use-copy"
import { cn } from "@/lib/utils"

interface CopyButtonProps {
  text: string
  label?: string
  /** Renders the word "Copy" beside the icon. */
  withLabel?: boolean
  className?: string
}

export function CopyButton({
  text,
  label = "Copy",
  withLabel = false,
  className,
}: CopyButtonProps) {
  const { copied, copy } = useCopy()

  return (
    <Button
      type="button"
      variant="ghost"
      size={withLabel ? "xs" : "icon-xs"}
      aria-label={copied ? "Copied" : label}
      onClick={() => void copy(text)}
      className={cn("text-muted-foreground hover:text-foreground", className)}
    >
      {copied ? <Check aria-hidden="true" /> : <Copy aria-hidden="true" />}
      {withLabel && <span>{copied ? "Copied" : label}</span>}
      {/* Announced to screen readers without needing a visible label. */}
      <span aria-live="polite" className="sr-only">
        {copied ? "Copied to clipboard" : ""}
      </span>
    </Button>
  )
}
