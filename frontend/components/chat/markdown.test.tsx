import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it } from "vitest"
import { Markdown } from "./markdown"
import { nodeToText } from "./code-block"

function renderMarkdown(content: string) {
  return render(<Markdown content={content} />)
}

describe("Markdown", () => {
  it("renders headings, paragraphs and emphasis", () => {
    renderMarkdown("# Title\n\nSome **bold** text.")

    expect(screen.getByRole("heading", { level: 1, name: "Title" })).toBeInTheDocument()
    expect(screen.getByText("bold")).toBeInTheDocument()
  })

  it("renders ordered and unordered lists", () => {
    renderMarkdown("- one\n- two\n\n1. first\n2. second")

    expect(screen.getAllByRole("list")).toHaveLength(2)
    expect(screen.getAllByRole("listitem")).toHaveLength(4)
  })

  it("renders a GFM table inside its own scroll container", () => {
    const { container } = renderMarkdown(
      "| Name | Role |\n| --- | --- |\n| Ada | Engineer |"
    )

    expect(screen.getByRole("table")).toBeInTheDocument()
    expect(screen.getByRole("cell", { name: "Ada" })).toBeInTheDocument()
    // A wide table must scroll inside its box rather than widening the page.
    expect(container.querySelector(".table-scroll")).toBeInTheDocument()
  })

  it("renders blockquotes and links, opening links safely", () => {
    renderMarkdown("> quoted\n\n[Example](https://example.com)")

    expect(screen.getByText("quoted")).toBeInTheDocument()
    const link = screen.getByRole("link", { name: "Example" })
    expect(link).toHaveAttribute("target", "_blank")
    // Assistant output is untrusted: no reaching back through window.opener.
    expect(link).toHaveAttribute("rel", expect.stringContaining("noopener"))
  })

  it("renders inline code without treating it as a code block", () => {
    const { container } = renderMarkdown("Use `print()` here.")

    expect(screen.getByText("print()")).toBeInTheDocument()
    expect(container.querySelector("pre")).toBeNull()
  })

  it("does not render raw HTML from a response", () => {
    const { container } = renderMarkdown(
      'Before <img src=x onerror="alert(1)"> <b>bold?</b> after'
    )

    // The HTML is shown as text, never parsed into live elements.
    expect(container.querySelector("img")).toBeNull()
    expect(container.querySelector("b")).toBeNull()
    expect(container.textContent).toContain("<b>bold?</b>")
  })

  describe("code blocks", () => {
    it("shows a language label and highlights the source", () => {
      const { container } = renderMarkdown(
        '```python\ndef hello():\n    print("Bhishma")\n```'
      )

      expect(screen.getByText("Python")).toBeInTheDocument()
      expect(container.querySelector("pre")).toBeInTheDocument()
      // rehype-highlight has tokenised the source.
      expect(container.querySelector(".hljs-keyword")).toBeInTheDocument()
    })

    it("scrolls horizontally rather than widening the page", () => {
      const { container } = renderMarkdown("```js\nconst x = 1\n```")

      expect(container.querySelector(".overflow-x-auto")).toBeInTheDocument()
    })

    it("labels a fence with no language", () => {
      renderMarkdown("```\nplain text\n```")
      expect(screen.getByText("Code")).toBeInTheDocument()
    })

    it("survives an unknown fence language", () => {
      // `ignoreMissing` keeps this from taking down the whole message.
      expect(() => renderMarkdown("```mermaid\ngraph TD;\n```")).not.toThrow()
      expect(screen.getByText("MERMAID")).toBeInTheDocument()
    })

    it("copies the original source, not the highlighted markup", async () => {
      // `userEvent.setup()` installs a working clipboard stub, so this reads
      // back what the button actually wrote.
      const user = userEvent.setup()
      renderMarkdown('```python\ndef hello():\n    print("Bhishma")\n```')

      await user.click(screen.getByRole("button", { name: /copy code/i }))

      expect(await navigator.clipboard.readText()).toBe(
        'def hello():\n    print("Bhishma")'
      )
    })
  })
})

describe("nodeToText", () => {
  it("flattens a highlighted node tree back to plain source", () => {
    const tree = (
      <>
        <span className="hljs-keyword">def</span> hello():
        <span>
          {"\n  "}
          <span>pass</span>
        </span>
      </>
    )

    expect(nodeToText(tree)).toBe("def hello():\n  pass")
  })

  it("ignores nullish and boolean children", () => {
    expect(nodeToText([null, undefined, false, "kept"])).toBe("kept")
  })
})
