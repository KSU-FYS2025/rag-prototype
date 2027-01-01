"""Counts the tokens the agents use per query."""

from contextvars import ContextVar
from dataclasses import dataclass

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.genai import types

from app.AI.audio_relay.tools import clarify_runner, navigate_runner


class TokenCounter:
    """Adds up the token usage Gemini reports."""

    def __init__(self) -> None:
        self.reports = 0
        self.input_tokens = 0
        self.thinking_tokens = 0
        self.output_tokens = 0

    def add(self, usage: types.GenerateContentResponseUsageMetadata | None) -> None:
        if usage is None:
            return
        self.reports += 1
        self.input_tokens += (usage.prompt_token_count or 0) + (
            usage.tool_use_prompt_token_count or 0
        )
        self.thinking_tokens += usage.thoughts_token_count or 0
        self.output_tokens += usage.candidates_token_count or 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.thinking_tokens + self.output_tokens


@dataclass
class QueryTokenUsage:
    """Tokens used on one query, summed over turns. Excludes the simulated user and judge.

    The live agent's tokens are None if Gemini never reported them.
    """

    # The live agent itself, including its speech
    live_input_tokens: int | None
    live_thinking_tokens: int | None
    live_output_tokens: int | None
    live_total_tokens: int | None
    # The text agents that the navigate and resolve_clarification tools run
    tool_input_tokens: int
    tool_thinking_tokens: int
    tool_output_tokens: int
    tool_total_tokens: int
    total_tokens: int | None


def to_query_token_usage(
    live_tokens: TokenCounter, tool_tokens: TokenCounter
) -> QueryTokenUsage:
    reported = live_tokens.reports > 0
    return QueryTokenUsage(
        live_input_tokens=live_tokens.input_tokens if reported else None,
        live_thinking_tokens=live_tokens.thinking_tokens if reported else None,
        live_output_tokens=live_tokens.output_tokens if reported else None,
        live_total_tokens=live_tokens.total_tokens if reported else None,
        tool_input_tokens=tool_tokens.input_tokens,
        tool_thinking_tokens=tool_tokens.thinking_tokens,
        tool_output_tokens=tool_tokens.output_tokens,
        tool_total_tokens=tool_tokens.total_tokens,
        total_tokens=(
            live_tokens.total_tokens + tool_tokens.total_tokens if reported else None
        ),
    )


# The counter of the conversation being run. Every conversation is its own asyncio task,
# and the tasks its tools start inherit this, so parallel conversations don't mix.
current_tool_tokens: ContextVar[TokenCounter | None] = ContextVar(
    "current_tool_tokens", default=None
)


class ToolTokenPlugin(BasePlugin):
    """Counts the tokens of every model call made inside the live agent's tools.

    The tools run their agents in separate runners, so the live session never sees them.
    """

    def __init__(self) -> None:
        super().__init__(name="tool_token_counter")

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> None:
        counter = current_tool_tokens.get()
        if counter is not None and not llm_response.partial:
            counter.add(llm_response.usage_metadata)


def count_tool_tokens() -> None:
    """Starts counting the tools' tokens. Call once, before any conversation."""
    plugin = ToolTokenPlugin()
    for runner in (navigate_runner, clarify_runner):
        runner.plugin_manager.register_plugin(plugin)
