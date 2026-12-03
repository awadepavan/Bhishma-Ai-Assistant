"""Tools other than memory: calculation, time, weather and web search.

Each tool is thin — validate, delegate to a provider, return a structured
`ToolResult` — and every call goes through `run_external_tool`, which owns the
budget, the timeout, error translation and diagnostics. A tool never raises
into the agent loop and never returns anything it did not actually obtain.
"""
