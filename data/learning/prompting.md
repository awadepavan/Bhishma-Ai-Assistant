# Prompting

Prompting techniques Pavan has studied. He asked for these as reference notes
with examples, which is what this file is.

Prompting is also part of his day job — it is listed among the things he has been
learning at Privy Stays.

## Techniques Studied

### Zero-shot prompting

Instruction only, no examples. Used for stable behaviour and safety rules — the
cheapest form, and the right default when the task is unambiguous.

### Few-shot prompting

A small number of worked examples showing the expected output shape. Cheaper
than a long prose explanation and usually more effective, especially on a small
model. Bhishma uses this for capability, tool and scope examples.

### One-shot and "shot" prompting generally

The same idea with a single example. Worth trying before adding more, since each
example costs prompt tokens on every request.

### Persona prompting

Giving the model an identity — who it is and who it serves. Bhishma's `IDENTITY`
block is this: "You are Bhishma, a personal AI assistant for one specific
person."

### Associative prompting

Connecting a new concept to something the model — or the reader — already knows,
so the association does the explaining. This mirrors how Pavan himself prefers to
learn, which is recorded in `preferences/learning-style.md`.

### System prompts

The instruction layer separate from the conversation. Carries identity,
behaviour, policy and precedence rules, and should state its boundaries in its
own voice rather than trusting data to describe itself.

### ChatML and INST formatting

The message-role formats different model families expect — system, user and
assistant turns in ChatML, and the `[INST]` wrapping used by some open models.
Relevant when moving between providers.

### Small-model prompt design

The practical finding that matters most: prompt length costs
instruction-following on a small model. Repeating a rule in several sections
makes behaviour worse, not better. One rule, in one place, stated once.

## Applied in Bhishma

Bhishma's system prompt is assembled per turn and layered:

```text
persona        who it is
behaviour      how to answer
scope policy   what it will and will not answer, plus examples
decision policy   how to choose between sources
few-shot       capability, tool and scope examples
accuracy       what it may not claim
grounding      evidence and currency rules
dynamic        only the blocks and tool rules this turn actually has
precedence     which source wins when sources disagree
```

The measured cost is about 1,170 tokens on a plain turn and about 1,680 with
memory rules and a memory block.

Two rules Pavan settled on while building it:

- A new tool gets **one line** of prompt, not a paragraph.
- Internal reasoning is never requested or exposed. The policy tells the model
  not to narrate hidden chain-of-thought.

## Details to Confirm Later

- Whether he wants a separate file of reusable prompt templates, as opposed to
  these technique notes
- Which techniques he has used in production at Privy Stays, beyond Bhishma
