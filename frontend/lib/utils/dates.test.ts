import { describe, expect, it } from "vitest"
import { groupByDate, groupForDate } from "./dates"

const NOW = new Date("2026-08-28T12:00:00Z")

/** Local time, so the buckets match what the user's own calendar would say. */
function at(daysAgo: number, hour = 12): string {
  const date = new Date(NOW)
  date.setDate(date.getDate() - daysAgo)
  date.setHours(hour, 0, 0, 0)
  return date.toISOString()
}

describe("groupForDate", () => {
  it("buckets by calendar day, not by elapsed hours", () => {
    expect(groupForDate(at(0, 1), NOW)).toBe("Today")
    // 23:00 yesterday is closer in hours than 01:00 today, but it is still
    // yesterday to the person reading the list.
    expect(groupForDate(at(1, 23), NOW)).toBe("Yesterday")
  })

  it("buckets the last week and everything older", () => {
    expect(groupForDate(at(3), NOW)).toBe("Previous 7 Days")
    expect(groupForDate(at(7), NOW)).toBe("Previous 7 Days")
    expect(groupForDate(at(8), NOW)).toBe("Older")
    expect(groupForDate(at(400), NOW)).toBe("Older")
  })

  it("treats an unparseable date as old rather than throwing", () => {
    expect(groupForDate("not-a-date", NOW)).toBe("Older")
  })
})

describe("groupByDate", () => {
  it("returns groups in a fixed order and omits empty ones", () => {
    const items = [
      { id: "a", updated_at: at(0) },
      { id: "b", updated_at: at(30) },
      { id: "c", updated_at: at(1) },
    ]

    const groups = groupByDate(items, (item) => item.updated_at, NOW)

    // "Previous 7 Days" has no members, so it does not appear at all.
    expect(groups.map((group) => group.label)).toEqual(["Today", "Yesterday", "Older"])
    expect(groups[0].items.map((item) => item.id)).toEqual(["a"])
  })

  it("preserves the order the API returned within a group", () => {
    const items = [
      { id: "first", updated_at: at(0, 15) },
      { id: "second", updated_at: at(0, 9) },
    ]

    const [today] = groupByDate(items, (item) => item.updated_at, NOW)
    expect(today.items.map((item) => item.id)).toEqual(["first", "second"])
  })

  it("returns nothing for an empty list", () => {
    expect(groupByDate([], () => "", NOW)).toEqual([])
  })
})
