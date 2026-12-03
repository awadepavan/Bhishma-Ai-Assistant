import { readdirSync, readFileSync, statSync } from "node:fs"
import { join, relative } from "node:path"
import { describe, expect, it } from "vitest"

const ROOT = process.cwd()
const SKIP_DIRS = new Set([
  "node_modules",
  ".next",
  ".git",
  "coverage",
  "out",
  "build",
])

function walk(dir: string, matches: (path: string) => boolean): string[] {
  const found: string[] = []
  for (const entry of readdirSync(dir)) {
    if (SKIP_DIRS.has(entry)) continue
    const full = join(dir, entry)
    if (statSync(full).isDirectory()) found.push(...walk(full, matches))
    else if (matches(full)) found.push(full)
  }
  return found
}

const SOURCE = /\.(ts|tsx|js|jsx|mjs|mts)$/
const ENV_FILES = /(^|[\\/])\.env(\.[^\\/]*)?$/

/**
 * Strips comments before scanning.
 *
 * Without this, a comment explaining *why* something is forbidden would itself
 * trip the guard — and the fix would be to delete the explanation, which is
 * exactly the wrong incentive.
 */
function codeOnly(contents: string): string {
  return contents.replace(/\/\*[\s\S]*?\*\//g, "").replace(/^[ \t]*\/\/.*$/gm, "")
}

/**
 * A build-time guard on the boundary that matters most.
 *
 * Anything prefixed `NEXT_PUBLIC_` is inlined into the JavaScript bundle and
 * shipped to every visitor. A provider key must never be reachable that way:
 * the browser talks only to Bhishma's own backend, and the key stays there.
 */
describe("no provider credentials reach the browser", () => {
  const envFiles = walk(ROOT, (path) => ENV_FILES.test(path))
  const sourceFiles = walk(ROOT, (path) => SOURCE.test(path))

  it("finds the env files it is meant to be checking", () => {
    // A guard that silently checks nothing is worse than no guard.
    expect(envFiles.length).toBeGreaterThan(0)
    expect(sourceFiles.length).toBeGreaterThan(0)
  })

  it("declares no NEXT_PUBLIC_ variable holding a key or secret", () => {
    const offenders: string[] = []

    for (const file of envFiles) {
      for (const line of readFileSync(file, "utf8").split("\n")) {
        const name = line.trim().split("=")[0]
        if (!name.startsWith("NEXT_PUBLIC_")) continue
        if (/(KEY|SECRET|TOKEN|PASSWORD|CREDENTIAL)/i.test(name)) {
          offenders.push(`${relative(ROOT, file)}: ${name}`)
        }
      }
    }

    expect(offenders).toEqual([])
  })

  it("never references a provider key from frontend source", () => {
    const offenders: string[] = []

    for (const file of sourceFiles) {
      // This file names the variables in order to forbid them.
      if (file.endsWith("security.test.ts")) continue
      const contents = codeOnly(readFileSync(file, "utf8"))
      if (/GEMINI_API_KEY|OPENAI_API_KEY|ANTHROPIC_API_KEY/.test(contents)) {
        offenders.push(relative(ROOT, file))
      }
    }

    expect(offenders).toEqual([])
  })

  it("exposes exactly one public variable: the backend URL", () => {
    const declared = new Set<string>()

    for (const file of envFiles) {
      for (const line of readFileSync(file, "utf8").split("\n")) {
        const name = line.trim().split("=")[0]
        if (name.startsWith("NEXT_PUBLIC_")) declared.add(name)
      }
    }

    expect([...declared]).toEqual(["NEXT_PUBLIC_BHISHMA_API_URL"])
  })
})

describe("assistant output is never trusted as HTML", () => {
  it("uses no dangerouslySetInnerHTML anywhere", () => {
    const offenders = walk(ROOT, (path) => SOURCE.test(path)).filter((file) => {
      if (file.endsWith("security.test.ts")) return false
      return codeOnly(readFileSync(file, "utf8")).includes("dangerouslySetInnerHTML")
    })

    expect(offenders.map((file) => relative(ROOT, file))).toEqual([])
  })

  it("does not enable raw HTML in the Markdown pipeline", () => {
    const markdown = codeOnly(
      readFileSync(join(ROOT, "components/chat/markdown.tsx"), "utf8")
    )

    // `rehype-raw` would turn a response's embedded HTML into live elements.
    expect(markdown).not.toContain("rehype-raw")
    expect(markdown).not.toContain("rehypeRaw")
  })
})
