"""Verify the configured LLM provider before building anything on top of it.

Run this first, and after any .env change:

    .venv/Scripts/python.exe scripts/verify_provider.py

It answers three questions with your real key:
  1. Is the key valid?
  2. Which models can this key actually use?
  3. Does the model named in .env work for a real chat request?
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.exceptions import BhishmaError  # noqa: E402
from app.providers.errors import translate_provider_error  # noqa: E402
from app.providers.registry import build_client, resolve_provider_config  # noqa: E402


# Gemini returns ids like "models/gemini-3.7-flash"; OpenAI returns bare ids.
def _normalise(model_id: str) -> str:
    return model_id.split("/", 1)[-1]


async def main() -> int:
    try:
        settings = get_settings()
        config = resolve_provider_config(settings)
    except Exception as exc:  # configuration problems, not API problems
        print(f"[config] {exc}")
        return 2

    print(f"Provider     : {config.name}")
    print(f"Base URL     : {config.base_url or '(provider default)'}")
    print(f"Model in .env: {config.chat_model}")
    print(f"API key      : ...{config.api_key[-4:]} (loaded from environment)")
    print("-" * 64)

    client = build_client(config, settings)

    # --- 1 & 2: key validity + model catalogue ------------------------------
    try:
        listing = await client.models.list()
        available = sorted(_normalise(m.id) for m in listing.data)
    except Exception as exc:
        err = translate_provider_error(exc)
        print(f"[FAIL] Could not list models: {err.user_message}")
        if err.detail:
            print(f"       detail: {err.detail}")
        return 1

    print(f"[OK] Key accepted. {len(available)} model(s) available:\n")
    for model_id in available:
        marker = "  <-- configured" if model_id == _normalise(config.chat_model) else ""
        print(f"  - {model_id}{marker}")

    if _normalise(config.chat_model) not in available:
        print(
            f"\n[WARN] '{config.chat_model}' is not in the list above. "
            "Pick one of these and set it as GEMINI_MODEL in .env."
        )

    # --- 3: a real chat request --------------------------------------------
    print("\n" + "-" * 64)
    print(f"Sending a test message to '{config.chat_model}'...")
    try:
        response = await client.chat.completions.create(
            model=config.chat_model,
            messages=[{"role": "user", "content": "Reply with exactly: Bhishma online."}],
            # Generous, deliberately: Gemini 3.x "thinking" models spend tokens on
            # internal reasoning that counts against max_tokens but never appears
            # in `content`. A tight budget returns an empty string, not an error.
            max_tokens=1024,
        )
    except Exception as exc:
        err = translate_provider_error(exc)
        print(f"[FAIL] {err.user_message}")
        if err.detail:
            print(f"       detail: {err.detail}")
        return 1
    finally:
        await client.close()

    choice = response.choices[0]
    reply = (choice.message.content or "").strip()
    usage = response.usage

    if not reply:
        print(f"[FAIL] Model returned no text (finish_reason={choice.finish_reason!r}).")
        if choice.finish_reason == "length":
            print("       The token budget was exhausted by internal reasoning.")
        return 1

    print(f"[OK] Model replied: {reply!r}")
    if usage:
        thinking = usage.total_tokens - usage.prompt_tokens - usage.completion_tokens
        print(
            f"     tokens: prompt={usage.prompt_tokens} "
            f"output={usage.completion_tokens} thinking={max(thinking, 0)}"
        )
        if thinking > 0:
            print(
                "     Note: this is a thinking model. Never cap max_tokens tightly, "
                "and expect billed tokens to exceed visible output."
            )
    print("\nProvider verified. You can now run: .venv/Scripts/python.exe -m app.cli")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except BhishmaError as exc:
        print(f"[error] {exc.user_message}")
        raise SystemExit(1) from None
