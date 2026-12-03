import { describe, expect, it } from "vitest"
import { SseByteDecoder, SseFrameParser } from "./parser"

/**
 * These tests exist because the parser must not depend on how a server, a
 * proxy, or a test double happens to chunk its output. Every case below is a
 * chunking pattern a real connection can produce.
 */
describe("SseFrameParser", () => {
  it("parses a single complete event in one chunk", () => {
    const parser = new SseFrameParser()
    const frames = parser.push('event: delta\ndata: {"text":"hello"}\n\n')

    expect(frames).toEqual([{ event: "delta", data: '{"text":"hello"}' }])
  })

  it("parses several events arriving in one chunk", () => {
    const parser = new SseFrameParser()
    const frames = parser.push(
      'event: conversation\ndata: {"conversation_id":"abc"}\n\n' +
        'event: delta\ndata: {"text":"one"}\n\n' +
        'event: delta\ndata: {"text":"two"}\n\n'
    )

    expect(frames).toHaveLength(3)
    expect(frames.map((frame) => frame.event)).toEqual([
      "conversation",
      "delta",
      "delta",
    ])
  })

  it("reassembles an event split across chunks", () => {
    const parser = new SseFrameParser()

    expect(parser.push("event: del")).toEqual([])
    expect(parser.push('ta\ndata: {"te')).toEqual([])
    expect(parser.push('xt":"split"}')).toEqual([])
    // The frame is only complete once the blank line arrives.
    expect(parser.push("\n\n")).toEqual([{ event: "delta", data: '{"text":"split"}' }])
  })

  it("emits nothing for a chunk that ends mid-frame", () => {
    const parser = new SseFrameParser()
    const frames = parser.push('event: delta\ndata: {"text":"incomplete"}\n')

    // One newline is not a frame terminator; two are.
    expect(frames).toEqual([])
  })

  it("handles a chunk holding the tail of one event and the head of the next", () => {
    const parser = new SseFrameParser()
    parser.push('event: delta\ndata: {"text":"a"}')

    const frames = parser.push('\n\nevent: delta\ndata: {"text":"b"}\n\n')
    expect(frames).toEqual([
      { event: "delta", data: '{"text":"a"}' },
      { event: "delta", data: '{"text":"b"}' },
    ])
  })

  it("preserves JSON text containing escaped newlines", () => {
    const parser = new SseFrameParser()
    const [frame] = parser.push('event: delta\ndata: {"text":"1\\n2\\n3"}\n\n')

    expect(JSON.parse(frame.data)).toEqual({ text: "1\n2\n3" })
  })

  it("joins multiple data lines with a newline, per the SSE spec", () => {
    const parser = new SseFrameParser()
    const [frame] = parser.push("event: note\ndata: first\ndata: second\n\n")

    expect(frame.data).toBe("first\nsecond")
  })

  it("accepts CRLF line endings", () => {
    const parser = new SseFrameParser()
    const frames = parser.push('event: delta\r\ndata: {"text":"crlf"}\r\n\r\n')

    expect(frames).toEqual([{ event: "delta", data: '{"text":"crlf"}' }])
  })

  it("ignores comment lines used as keepalives", () => {
    const parser = new SseFrameParser()
    const frames = parser.push(': keepalive\n\nevent: delta\ndata: {"text":"x"}\n\n')

    // The comment block carries no data field, so it produces no frame.
    expect(frames).toEqual([{ event: "delta", data: '{"text":"x"}' }])
  })

  it("defaults the event name to message when none is given", () => {
    const parser = new SseFrameParser()
    const [frame] = parser.push("data: bare\n\n")

    expect(frame.event).toBe("message")
  })

  it("flushes a trailing frame that was never terminated", () => {
    const parser = new SseFrameParser()
    parser.push('event: done\ndata: {"conversation_id":"abc"}')

    expect(parser.flush()).toEqual([
      { event: "done", data: '{"conversation_id":"abc"}' },
    ])
  })
})

describe("SseByteDecoder", () => {
  const encode = (text: string) => new TextEncoder().encode(text)

  it("decodes a frame delivered as bytes", () => {
    const decoder = new SseByteDecoder()
    const frames = decoder.push(encode('event: delta\ndata: {"text":"bytes"}\n\n'))

    expect(frames).toEqual([{ event: "delta", data: '{"text":"bytes"}' }])
  })

  it("reassembles a multi-byte character split across chunks", () => {
    const decoder = new SseByteDecoder()
    // "नमस्ते" and an emoji: every one of these is multi-byte in UTF-8.
    const payload = 'event: delta\ndata: {"text":"नमस्ते 🙏"}\n\n'
    const bytes = encode(payload)

    // Split at a byte offset that lands inside a character, which is exactly
    // what a naive decoder turns into replacement characters.
    const cut = 30
    expect(decoder.push(bytes.slice(0, cut))).toEqual([])
    const frames = decoder.push(bytes.slice(cut))

    expect(JSON.parse(frames[0].data)).toEqual({ text: "नमस्ते 🙏" })
  })

  it("reassembles a stream split one byte at a time", () => {
    const decoder = new SseByteDecoder()
    const bytes = encode('event: delta\ndata: {"text":"é€"}\n\n')

    const frames = []
    for (const byte of bytes) {
      frames.push(...decoder.push(new Uint8Array([byte])))
    }

    expect(frames).toHaveLength(1)
    expect(JSON.parse(frames[0].data)).toEqual({ text: "é€" })
  })
})
