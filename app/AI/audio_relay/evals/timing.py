"""Measures how long the live agent takes per query."""

import time
from dataclasses import dataclass

from google.adk.agents import LiveRequestQueue
from google.adk.events import Event


@dataclass
class QueryTiming:
    """Seconds spent on one query. Excludes connecting and the simulated user's thinking."""

    turns: int
    # User's first message -> the agent's first audio, which may just be small talk
    first_speech_seconds: float | None
    # User's message -> the last tool result, i.e. when Unity would get its actions.
    # Summed over turns. None if the agent never called a tool.
    result_seconds: float | None
    # User's message -> the agent is done talking. Summed over turns.
    total_seconds: float


class TurnTimer:
    """Notes when things happen during one user turn."""

    def __init__(self) -> None:
        self.sent_at: float | None = None
        self.first_speech_at: float | None = None
        self.last_result_at: float | None = None
        self.finished_at: float | None = None

    def message_sent(self) -> None:
        # Only the user's message counts, not the tool results sent after it
        if self.sent_at is None:
            self.sent_at = time.perf_counter()

    def event_received(self, event: Event) -> None:
        now = time.perf_counter()
        parts = (event.content and event.content.parts) or []
        if self.first_speech_at is None and any(part.inline_data for part in parts):
            self.first_speech_at = now
        if event.get_function_responses():
            self.last_result_at = now
        self.finished_at = now

    def seconds_until(self, moment: float | None) -> float | None:
        if moment is None or self.sent_at is None:
            return None
        return moment - self.sent_at


class TimedLiveRequestQueue(LiveRequestQueue):
    """Tells the current turn's timer when ADK takes a message to send it.

    ADK only reads the queue once it has connected, which can be after the first message
    was queued. Starting the clock here keeps the connection time out of the first turn.
    """

    def __init__(self) -> None:
        super().__init__()
        self.turn_timer: TurnTimer | None = None

    async def get(self):
        request = await super().get()
        if self.turn_timer:
            self.turn_timer.message_sent()
        return request


def to_query_timing(turns: list[TurnTimer]) -> QueryTiming:
    results = [turn.seconds_until(turn.last_result_at) for turn in turns]
    results = [seconds for seconds in results if seconds is not None]
    return QueryTiming(
        turns=len(turns),
        first_speech_seconds=(
            turns[0].seconds_until(turns[0].first_speech_at) if turns else None
        ),
        result_seconds=sum(results) if results else None,
        total_seconds=sum(turn.seconds_until(turn.finished_at) or 0 for turn in turns),
    )
