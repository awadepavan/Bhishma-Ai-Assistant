"""A fake Model so agent-level tests cost zero Gemini quota.

`RecordingModel` implements the SDK's `Model` interface, records the input
items it was handed, and returns a scripted reply. That is enough to prove the
thing Phase 3 actually claims: that history loaded from our database reaches
the model on a later run.
"""

from __future__ import annotations

import json
from typing import Any

from agents import Model, ModelResponse
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)


def _tool_names(tools: Any) -> list[str]:
    """Names of the tools the SDK actually offered on one call."""
    return [getattr(tool, "name", str(tool)) for tool in (tools or [])]


def _output_message(text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id="msg_fake",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )


class RecordingModel(Model):
    """Returns canned replies and remembers what it was asked."""

    def __init__(self, replies: list[str] | None = None) -> None:
        self.replies = list(replies or ["ok"])
        self.calls: list[list[dict[str, Any]]] = []
        self.system_instructions: list[str | None] = []
        # Tool names offered per call — how routing tests prove a general
        # question reaches the model with no tool schemas at all.
        self.tools_seen: list[list[str]] = []

    def _next_reply(self) -> str:
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]

    def received_text(self, call_index: int = -1) -> str:
        """All text the model saw on a given call, flattened for assertions."""
        items = self.calls[call_index]
        chunks: list[str] = []
        for item in items:
            content = item.get("content") if isinstance(item, dict) else None
            if isinstance(content, str):
                chunks.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        chunks.append(part["text"])
        return "\n".join(chunks)

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[dict[str, Any]],
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
        **kwargs: Any,
    ) -> ModelResponse:
        items = [{"role": "user", "content": input}] if isinstance(input, str) else list(input)
        self.calls.append(items)
        self.system_instructions.append(system_instructions)
        self.tools_seen.append(_tool_names(tools))
        return ModelResponse(
            output=[_output_message(self._next_reply())],
            usage=Usage(),
            response_id="resp_fake",
        )

    async def stream_response(
        self,
        system_instructions: str | None = None,
        input: str | list[dict[str, Any]] = "",
        *args: Any,
        **kwargs: Any,
    ):
        """Emit the same Responses-API event sequence a real model would.

        Word-by-word rather than one blob, so tests can prove deltas actually
        arrive incrementally instead of being split from a finished string.
        """
        items = [{"role": "user", "content": input}] if isinstance(input, str) else list(input)
        self.calls.append(items)
        self.system_instructions.append(system_instructions)
        # Positional, as the SDK passes them: model_settings, then tools.
        self.tools_seen.append(_tool_names(kwargs.get("tools", args[1] if len(args) > 1 else None)))

        text = self._next_reply()
        response = _fake_response(text)
        sequence = 0

        yield ResponseCreatedEvent(
            response=response, sequence_number=sequence, type="response.created"
        )

        for chunk in _chunk_text(text):
            sequence += 1
            yield ResponseTextDeltaEvent(
                content_index=0,
                delta=chunk,
                item_id="msg_fake",
                logprobs=[],
                output_index=0,
                sequence_number=sequence,
                type="response.output_text.delta",
            )

        yield ResponseCompletedEvent(
            response=response, sequence_number=sequence + 1, type="response.completed"
        )


class ToolCallingModel(Model):
    """Calls one tool on its first turn, then replies with text.

    Lets us exercise the full agent loop — tool invocation, tool result fed
    back, final answer — without a real provider.
    """

    def __init__(
        self,
        *,
        tool_name: str,
        arguments: dict[str, Any],
        final_reply: str = "Done.",
    ) -> None:
        self.tool_name = tool_name
        self.arguments = arguments
        self.final_reply = final_reply
        self.calls: list[list[dict[str, Any]]] = []
        self.system_instructions: list[str | None] = []
        self._called = False

    def received_text(self, call_index: int = -1) -> str:
        return RecordingModel.received_text(self, call_index)  # type: ignore[arg-type]

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[dict[str, Any]],
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        *,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any = None,
        **kwargs: Any,
    ) -> ModelResponse:
        items = [{"role": "user", "content": input}] if isinstance(input, str) else list(input)
        self.calls.append(items)
        self.system_instructions.append(system_instructions)

        if not self._called:
            self._called = True
            call = ResponseFunctionToolCall(
                id="fc_fake",
                call_id="call_fake_1",
                type="function_call",
                name=self.tool_name,
                arguments=json.dumps(self.arguments),
            )
            return ModelResponse(output=[call], usage=Usage(), response_id="resp_tool")

        return ModelResponse(
            output=[_output_message(self.final_reply)], usage=Usage(), response_id="resp_final"
        )

    async def stream_response(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError


class ScriptedToolModel(Model):
    """Calls a scripted sequence of tools, one per model call, then replies.

    The generalised agent loop in miniature: model -> tool -> result -> model
    -> another tool -> result -> model -> answer. Every tool output is kept, so
    a test can assert on exactly what the model was handed back.
    """

    def __init__(self, steps: list[tuple[str, dict[str, Any]]], final_reply: str = "Done.") -> None:
        self.steps = list(steps)
        self.final_reply = final_reply
        self.calls: list[list[dict[str, Any]]] = []
        self.system_instructions: list[str | None] = []
        self.tools_seen: list[list[str]] = []
        self._index = 0

    def tool_outputs(self) -> list[str]:
        """Every function_call_output the model has been given, in order."""
        found: list[str] = []
        for item in self.calls[-1] if self.calls else []:
            if isinstance(item, dict) and item.get("type") == "function_call_output":
                found.append(str(item.get("output")))
        return found

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[dict[str, Any]],
        model_settings: Any,
        tools: Any,
        output_schema: Any,
        handoffs: Any,
        tracing: Any,
        **kwargs: Any,
    ) -> ModelResponse:
        items = [{"role": "user", "content": input}] if isinstance(input, str) else list(input)
        self.calls.append(items)
        self.system_instructions.append(system_instructions)
        self.tools_seen.append(_tool_names(tools))

        if self._index < len(self.steps):
            name, arguments = self.steps[self._index]
            self._index += 1
            call = ResponseFunctionToolCall(
                id=f"fc_scripted_{self._index}",
                call_id=f"call_scripted_{self._index}",
                type="function_call",
                name=name,
                arguments=json.dumps(arguments),
            )
            return ModelResponse(output=[call], usage=Usage(), response_id="resp_tool")

        return ModelResponse(
            output=[_output_message(self.final_reply)], usage=Usage(), response_id="resp_final"
        )

    async def stream_response(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise NotImplementedError


def _fake_response(text: str) -> Response:
    """Minimal Responses object carrying one completed assistant message."""
    return Response(
        id="resp_fake",
        created_at=0.0,
        model="fake-model",
        object="response",
        output=[_output_message(text)],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


def _chunk_text(text: str) -> list[str]:
    """Split into word-sized pieces, keeping the text exactly reconstructable."""
    if not text:
        return []
    parts = text.split(" ")
    return [part if index == 0 else " " + part for index, part in enumerate(parts)]
