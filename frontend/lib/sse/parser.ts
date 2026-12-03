/**
 * A buffered server-sent-events frame parser.
 *
 * The single most important property here: nothing may assume that one network
 * chunk equals one event. A chunk can carry half a frame, several frames, or
 * split a multi-byte UTF-8 character down the middle. The parser therefore
 * keeps a text buffer and only emits frames it has seen terminated by a blank
 * line.
 */

export interface SseFrame {
  /** Defaults to "message" when the stream omits an event name, per the spec. */
  event: string
  /** Multiple `data:` lines are joined with newlines, per the spec. */
  data: string
}

const DEFAULT_EVENT = "message"

export class SseFrameParser {
  private buffer = ""

  /** Feed decoded text; get back every frame that is now complete. */
  push(chunk: string): SseFrame[] {
    if (!chunk) return []
    // Normalise line endings first so frame splitting has one case to handle.
    this.buffer += chunk.replace(/\r\n/g, "\n").replace(/\r/g, "\n")

    const frames: SseFrame[] = []
    let separator = this.buffer.indexOf("\n\n")
    while (separator !== -1) {
      const block = this.buffer.slice(0, separator)
      this.buffer = this.buffer.slice(separator + 2)
      const frame = parseBlock(block)
      if (frame) frames.push(frame)
      separator = this.buffer.indexOf("\n\n")
    }
    return frames
  }

  /**
   * Emit a trailing frame that was never terminated by a blank line.
   *
   * A well-behaved server always sends the terminator, but a connection that
   * closes cleanly right after the last frame should not silently lose it.
   */
  flush(): SseFrame[] {
    const remaining = this.buffer.trim()
    this.buffer = ""
    if (!remaining) return []
    const frame = parseBlock(remaining)
    return frame ? [frame] : []
  }
}

function parseBlock(block: string): SseFrame | null {
  let event = DEFAULT_EVENT
  const dataLines: string[] = []
  let sawData = false

  for (const line of block.split("\n")) {
    // A line starting with a colon is a comment, commonly used as a keepalive.
    if (line.startsWith(":")) continue

    const colon = line.indexOf(":")
    const field = colon === -1 ? line : line.slice(0, colon)
    // Exactly one leading space after the colon is stripped, per the spec.
    let value = colon === -1 ? "" : line.slice(colon + 1)
    if (value.startsWith(" ")) value = value.slice(1)

    if (field === "event") {
      event = value
    } else if (field === "data") {
      dataLines.push(value)
      sawData = true
    }
    // `id` and `retry` are meaningless here: Bhishma streams are not resumable.
  }

  if (!sawData) return null
  return { event, data: dataLines.join("\n") }
}

/**
 * Decodes a byte stream into complete SSE frames.
 *
 * `TextDecoder` with `stream: true` is what makes a UTF-8 character split
 * across two chunks come back intact rather than as replacement characters.
 */
export class SseByteDecoder {
  private readonly decoder = new TextDecoder("utf-8")
  private readonly parser = new SseFrameParser()

  push(bytes: Uint8Array): SseFrame[] {
    return this.parser.push(this.decoder.decode(bytes, { stream: true }))
  }

  flush(): SseFrame[] {
    const tail = this.parser.push(this.decoder.decode())
    return [...tail, ...this.parser.flush()]
  }
}
