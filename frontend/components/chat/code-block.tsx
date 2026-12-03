"use client"

import { Children, isValidElement, type ReactElement, type ReactNode } from "react"
import { CopyButton } from "./copy-button"

/** Flatten a highlighted node tree back to its original source text. */
export function nodeToText(node: ReactNode): string {
  if (node === null || node === undefined || typeof node === "boolean") return ""
  if (typeof node === "string" || typeof node === "number") return String(node)
  if (Array.isArray(node)) return node.map(nodeToText).join("")
  if (isValidElement(node)) {
    const props = node.props as { children?: ReactNode }
    return nodeToText(props.children)
  }
  return ""
}

const LANGUAGE_LABELS: Record<string, string> = {
  js: "JavaScript",
  javascript: "JavaScript",
  ts: "TypeScript",
  typescript: "TypeScript",
  jsx: "JSX",
  tsx: "TSX",
  py: "Python",
  python: "Python",
  sh: "Shell",
  bash: "Bash",
  shell: "Shell",
  json: "JSON",
  yaml: "YAML",
  yml: "YAML",
  sql: "SQL",
  css: "CSS",
  html: "HTML",
  xml: "XML",
  md: "Markdown",
  markdown: "Markdown",
  go: "Go",
  rust: "Rust",
  java: "Java",
  c: "C",
  cpp: "C++",
  dockerfile: "Dockerfile",
  ini: "INI",
  toml: "TOML",
}

function labelFor(language: string | undefined): string {
  if (!language) return "Code"
  return LANGUAGE_LABELS[language] ?? language.toUpperCase()
}

/**
 * A fenced code block: language label, copy action, and its own horizontal
 * scroll so a long line never widens the page.
 *
 * Replaces `pre` rather than `code`, because that is where react-markdown puts
 * a fenced block — inline code is left to the prose stylesheet.
 */
export function CodeBlock({ children }: { children?: ReactNode }) {
  const codeElement = Children.toArray(children).find(isValidElement) as
    | ReactElement<{ className?: string; children?: ReactNode }>
    | undefined

  const className = codeElement?.props?.className ?? ""
  const language = /language-([\w-]+)/.exec(className)?.[1]
  const source = nodeToText(codeElement?.props?.children).replace(/\n$/, "")

  return (
    <figure className="group/code my-4 overflow-hidden rounded-lg border border-border bg-code-surface">
      <figcaption className="flex items-center justify-between gap-2 border-b border-border px-3 py-1.5">
        <span className="text-xs font-medium text-muted-foreground">
          {labelFor(language)}
        </span>
        {/* Visible on hover or focus at desktop sizes; always visible on
            touch, where there is no hover to reveal it. */}
        <CopyButton
          text={source}
          label="Copy code"
          className="opacity-100 transition-opacity sm:opacity-0 sm:group-hover/code:opacity-100 sm:focus-visible:opacity-100"
        />
      </figcaption>
      <div className="overflow-x-auto">
        <pre className="w-fit min-w-full p-3 text-[0.8125rem] leading-relaxed">
          <code className={className}>{codeElement?.props?.children}</code>
        </pre>
      </div>
    </figure>
  )
}
