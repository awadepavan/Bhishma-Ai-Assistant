"""Deciding what one turn needs before the model is called.

Three layers, each testable on its own:

* `signals`    — what the message itself says, from text alone. Pure.
* `vocabulary` — what the user's own stores contain, read locally. No provider.
* `router`     — combines the two into a `CapabilityDecision`. Pure.

Nothing here calls a chat model or an embedding model. Routing is the step
that decides whether those requests are worth making, so it cannot be one.
"""
