"""Reports the time and tokens each query took, and statistics per query category."""

import csv
from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import mean, median

from app.AI.audio_relay.evals.timing import QueryTiming
from app.AI.audio_relay.evals.token_usage import QueryTokenUsage


@dataclass
class QueryMeasurements:
    timing: QueryTiming
    tokens: QueryTokenUsage


def format_seconds(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds:.2f}s"


def format_tokens(tokens: float | None) -> str:
    return "-" if tokens is None else f"{tokens:,.0f}"


def print_table(
    title: str,
    values_by_category: dict[str, list[float | None]],
    format_value: Callable[[float | None], str],
) -> None:
    """Prints one row of statistics per category. Missing values are left out."""
    print(f"\n{title}")
    print(
        f"  {'Category':<22}{'Queries':>8}"
        f"{'Mean':>10}{'Median':>10}{'Min':>10}{'Max':>10}"
    )
    for category, values in values_by_category.items():
        known = [value for value in values if value is not None]
        statistics = (
            [mean(known), median(known), min(known), max(known)]
            if known
            else [None] * 4
        )
        print(
            f"  {category:<22}{len(known):>8}"
            + "".join(f"{format_value(value):>10}" for value in statistics)
        )


def print_statistics_by_category(
    measurements: dict[str, QueryMeasurements], categories: dict[str, str]
) -> None:
    """Prints statistics per category. Both arguments are keyed by eval id."""
    by_category: dict[str, list[QueryMeasurements]] = defaultdict(list)
    for eval_id, measured in measurements.items():
        by_category[categories[eval_id]].append(measured)
    if len(by_category) > 1:
        by_category["All"] = list(measurements.values())

    for title, field in (
        ("Time to first speech", "first_speech_seconds"),
        ("Time to result", "result_seconds"),
        ("Total time, including speaking", "total_seconds"),
    ):
        values = {
            category: [getattr(m.timing, field) for m in measured]
            for category, measured in by_category.items()
        }
        print_table(title, values, format_seconds)

    for title, field in (
        ("Live agent input tokens", "live_input_tokens"),
        ("Live agent thinking tokens", "live_thinking_tokens"),
        ("Live agent output tokens", "live_output_tokens"),
        ("Tool input tokens", "tool_input_tokens"),
        ("Tool thinking tokens", "tool_thinking_tokens"),
        ("Tool output tokens", "tool_output_tokens"),
        ("Total tokens, live agent and tools", "total_tokens"),
    ):
        values = {
            category: [getattr(m.tokens, field) for m in measured]
            for category, measured in by_category.items()
        }
        print_table(title, values, format_tokens)


def save_measurements(
    path: Path,
    queries: dict[str, str],
    categories: dict[str, str],
    statuses: dict[str, str],
    measurements: dict[str, QueryMeasurements],
) -> None:
    """Writes one CSV row per query. Every dict is keyed by eval id.

    Queries whose conversation broke weren't measured, so those columns are left empty.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["eval_id", "category", "query", "status"]
            + [field.name for field in fields(QueryTiming)]
            + [field.name for field in fields(QueryTokenUsage)],
        )
        writer.writeheader()
        for eval_id, query in queries.items():
            row = {
                "eval_id": eval_id,
                "category": categories[eval_id],
                "query": query,
                "status": statuses.get(eval_id, ""),
            }
            if measured := measurements.get(eval_id):
                row |= asdict(measured.timing) | asdict(measured.tokens)
            writer.writerow(row)
