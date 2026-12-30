"""Measures how long the live agent takes per query, and reports it per category."""

import csv
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import mean, median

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

    ADK only connects once the first turn has started, and only reads the queue once
    connected. Starting the clock here keeps the connection time out of the first turn.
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


def format_seconds(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds:.2f}s"


def print_timings_by_category(
    timings: dict[str, QueryTiming], categories: dict[str, str]
) -> None:
    """Prints statistics per category. Both arguments are keyed by eval id."""
    timings_by_category: dict[str, list[QueryTiming]] = defaultdict(list)
    for eval_id, timing in timings.items():
        timings_by_category[categories[eval_id]].append(timing)
    if len(timings_by_category) > 1:
        timings_by_category["All"] = list(timings.values())

    for title, field in (
        ("Time to first speech", "first_speech_seconds"),
        ("Time to result", "result_seconds"),
        ("Total time, including speaking", "total_seconds"),
    ):
        print(f"\n{title}")
        print(
            f"  {'Category':<22}{'Queries':>8}"
            f"{'Mean':>10}{'Median':>10}{'Min':>10}{'Max':>10}"
        )
        for category, category_timings in timings_by_category.items():
            values = [getattr(timing, field) for timing in category_timings]
            values = [value for value in values if value is not None]
            statistics = (
                [mean(values), median(values), min(values), max(values)]
                if values
                else [None] * 4
            )
            print(
                f"  {category:<22}{len(values):>8}"
                + "".join(f"{format_seconds(value):>10}" for value in statistics)
            )


def save_timings(
    path: Path,
    queries: dict[str, str],
    categories: dict[str, str],
    statuses: dict[str, str],
    timings: dict[str, QueryTiming],
) -> None:
    """Writes one CSV row per query. Every dict is keyed by eval id.

    Queries whose conversation broke have no timing, so those columns are left empty.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["eval_id", "category", "query", "status"]
            + [field.name for field in fields(QueryTiming)],
        )
        writer.writeheader()
        for eval_id, query in queries.items():
            timing = timings.get(eval_id)
            writer.writerow(
                {
                    "eval_id": eval_id,
                    "category": categories[eval_id],
                    "query": query,
                    "status": statuses.get(eval_id, ""),
                    **(asdict(timing) if timing else {}),
                }
            )
