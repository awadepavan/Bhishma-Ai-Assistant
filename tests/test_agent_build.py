"""Phase 2 tests: the agent is assembled correctly without touching the network."""

from __future__ import annotations

from app.agents.bhishma import AGENT_NAME, build_bhishma_agent
from app.agents.instructions import build_instructions


class TestInstructions:
    def test_persona_is_present(self):
        text = build_instructions()
        assert "Bhishma" in text
        assert "Runtime date and time:" in text

    def test_known_context_is_injected_when_supplied(self):
        text = build_instructions("The user is learning Rust.")
        assert "The user is learning Rust." in text

    def test_no_context_block_when_nothing_is_known(self):
        assert "already know about the user" not in build_instructions()

    def test_career_guidance_requires_real_evidence(self):
        text = build_instructions()
        assert "Never invent career achievements" in text
        assert "documented facts, assessment" in text


class TestAgentFactory:
    def test_builds_with_injected_model(self):
        agent = build_bhishma_agent(model="fake-model")
        assert agent.name == AGENT_NAME
        assert agent.model == "fake-model"
        # Attached is not offered: each tool is shown to the model only when
        # routing says the turn needs it (see test_capability_pipeline.py).
        assert {tool.name for tool in agent.tools} == {
            "remember_information",
            "search_memory",
            "list_memories",
            "update_memory",
            "forget_memory",
            "get_user_profile",
            "update_user_profile",
            "calculate",
            "get_current_time",
            "get_current_weather",
            "web_search",
        }

    def test_memory_tools_can_be_omitted(self):
        agent = build_bhishma_agent(model="fake-model", with_memory_tools=False)
        assert not {tool.name for tool in agent.tools} & {"remember_information", "search_memory"}

    def test_all_tools_can_be_omitted(self):
        agent = build_bhishma_agent(
            model="fake-model", with_memory_tools=False, with_external_tools=False
        )
        assert agent.tools == []

    def test_context_reaches_the_agent_instructions(self):
        agent = build_bhishma_agent(model="fake-model", known_context="Prefers Python.")
        assert "Prefers Python." in agent.instructions
