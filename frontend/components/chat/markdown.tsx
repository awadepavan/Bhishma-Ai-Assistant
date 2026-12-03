"use client"

import { memo } from "react"
import ReactMarkdown from "react-markdown"
import remarkGfm from "remark-gfm"
import rehypeHighlight from "rehype-highlight"
import { CodeBlock } from "./code-block"

// A curated language set rather than highlight.js's full "common" bundle.
// Loading every language would be the single largest thing this app ships,
// for grammars an assistant answering programming questions rarely emits.
import bash from "highlight.js/lib/languages/bash"
import c from "highlight.js/lib/languages/c"
import cpp from "highlight.js/lib/languages/cpp"
import css from "highlight.js/lib/languages/css"
import dockerfile from "highlight.js/lib/languages/dockerfile"
import go from "highlight.js/lib/languages/go"
import ini from "highlight.js/lib/languages/ini"
import java from "highlight.js/lib/languages/java"
import javascript from "highlight.js/lib/languages/javascript"
import json from "highlight.js/lib/languages/json"
import markdown from "highlight.js/lib/languages/markdown"
import python from "highlight.js/lib/languages/python"
import rust from "highlight.js/lib/languages/rust"
import sql from "highlight.js/lib/languages/sql"
import typescript from "highlight.js/lib/languages/typescript"
import xml from "highlight.js/lib/languages/xml"
import yaml from "highlight.js/lib/languages/yaml"

const LANGUAGES = {
  bash,
  c,
  cpp,
  css,
  dockerfile,
  go,
  ini,
  java,
  javascript,
  json,
  markdown,
  python,
  rust,
  sql,
  typescript,
  xml,
  yaml,
}

// `ignoreMissing` keeps an unknown fence label (```mermaid) from throwing and
// taking the whole message down with it.
const REHYPE_PLUGINS = [[rehypeHighlight, { languages: LANGUAGES, ignoreMissing: true }]] as never
const REMARK_PLUGINS = [remarkGfm]

const COMPONENTS = {
  pre: CodeBlock,
  // A wide table scrolls inside its own box rather than stretching the page.
  table: ({ children, ...props }: React.ComponentProps<"table">) => (
    <div className="table-scroll">
      <table {...props}>{children}</table>
    </div>
  ),
  a: ({ children, ...props }: React.ComponentProps<"a">) => (
    // Assistant output is untrusted text: never let a link reach back into
    // this page through window.opener.
    <a {...props} target="_blank" rel="noopener noreferrer nofollow">
      {children}
    </a>
  ),
}

/**
 * Renders assistant Markdown.
 *
 * `rehype-raw` is deliberately absent, so embedded HTML in a response is shown
 * as text rather than executed. Nothing here uses `dangerouslySetInnerHTML`.
 *
 * Memoised on `content`: during streaming the surrounding list re-renders on
 * every delta, and only the message actually growing should re-parse.
 */
export const Markdown = memo(function Markdown({ content }: { content: string }) {
  return (
    <div className="bhishma-prose">
      <ReactMarkdown
        remarkPlugins={REMARK_PLUGINS}
        rehypePlugins={REHYPE_PLUGINS}
        components={COMPONENTS}
      >
        {content}
      </ReactMarkdown>
    </div>
  )
})
