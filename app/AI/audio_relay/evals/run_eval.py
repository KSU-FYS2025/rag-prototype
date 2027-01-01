"""Runs the full_agent eval scenarios against the live agent.

From the project root:
    uv run python -m app.AI.audio_relay.evals.run_eval
    uv run python -m app.AI.audio_relay.evals.run_eval --only "Room 2224"

Results are saved to app/AI/audio_relay/.adk/eval_history, like `adk eval` does, along
with a .timings.csv of the time and tokens each query took. Use --parallelism 1 when the
times matter, since conversations running at once can slow each other down.
"""

import argparse
import asyncio
import json
import re
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from google.adk import Runner
from google.adk.evaluation.base_eval_service import (
    EvaluateConfig,
    EvaluateRequest,
    InferenceResult,
    InferenceStatus,
)
from google.adk.evaluation.conversation_scenarios import ConversationScenarios
from google.adk.evaluation.eval_case import EvalCase, SessionInput
from google.adk.evaluation.eval_config import (
    LiveModelConfig,
    get_eval_metrics_from_config,
    get_evaluation_criteria_or_default,
)
from google.adk.evaluation.in_memory_eval_sets_manager import InMemoryEvalSetsManager
from google.adk.evaluation.local_eval_service import LocalEvalService
from google.adk.evaluation.local_eval_set_results_manager import (
    LocalEvalSetResultsManager,
)
from google.adk.evaluation.metric_evaluator_registry import (
    register_custom_metrics_from_config,
)
from google.adk.evaluation.simulation.user_simulator_provider import (
    UserSimulatorProvider,
)
from google.adk.sessions import InMemorySessionService

from app.AI.audio_relay.agent import root_agent
from app.AI.audio_relay.evals.live_conversation import run_live_conversation
from app.AI.audio_relay.evals.report import (
    QueryMeasurements,
    format_seconds,
    format_tokens,
    print_statistics_by_category,
    save_measurements,
)
from app.AI.audio_relay.evals.token_usage import count_tool_tokens

APP_NAME = "audio_relay"
USER_ID = "user"
EVAL_SET_ID = "audio_relay_excel_scenarios"

# run_eval.py -> evals -> audio_relay -> AI -> app -> project root
AGENTS_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_PATH = Path(__file__).with_name("test_config.json")
# Shared with the text agent's eval so that both answer the same queries
SCENARIOS_PATH = AGENTS_DIR / "full_agent" / "evals" / "excel_scenarios.json"
# [query, category] pairs
CATEGORIES_PATH = PROJECT_ROOT / "results" / "ExcelQueries.json"
EVAL_HISTORY_DIR = AGENTS_DIR / APP_NAME / ".adk" / "eval_history"


def load_eval_cases(only: str) -> list[EvalCase]:
    """Loads the scenarios whose starting prompt contains `only`."""
    scenarios = ConversationScenarios.model_validate_json(
        SCENARIOS_PATH.read_text(encoding="utf-8")
    ).scenarios
    return [
        EvalCase(
            eval_id=f"{i:02d}_{re.sub(r'\W+', '_', scenario.starting_prompt)[:45]}",
            conversation_scenario=scenario,
            session_input=SessionInput(app_name=APP_NAME, user_id=USER_ID),
        )
        for i, scenario in enumerate(scenarios)
        if only.lower() in scenario.starting_prompt.lower()
    ]


def look_up_categories(queries: dict[str, str]) -> dict[str, str]:
    """Returns the category of each query, keyed by eval id like `queries`."""
    category_by_query = dict(json.loads(CATEGORIES_PATH.read_text(encoding="utf-8")))
    missing = [query for query in queries.values() if query not in category_by_query]
    if missing:
        raise SystemExit(f"These queries have no category in {CATEGORIES_PATH}: {missing}")
    return {eval_id: category_by_query[query] for eval_id, query in queries.items()}


async def run_eval(only: str, parallelism: int) -> None:
    eval_cases = load_eval_cases(only)
    if not eval_cases:
        raise SystemExit(f"No scenario's starting prompt contains {only!r}.")

    # These are all keyed by eval id
    queries = {
        case.eval_id: case.conversation_scenario.starting_prompt for case in eval_cases
    }
    categories = look_up_categories(queries)
    measurements: dict[str, QueryMeasurements] = {}
    statuses: dict[str, str] = {}
    count_tool_tokens()

    eval_config = get_evaluation_criteria_or_default(str(CONFIG_PATH))
    live_model_config = eval_config.live_model_config or LiveModelConfig()
    user_simulator_provider = UserSimulatorProvider(eval_config.user_simulator_config)
    session_service = InMemorySessionService()
    runner = Runner(
        app_name=APP_NAME, agent=root_agent, session_service=session_service
    )
    semaphore = asyncio.Semaphore(parallelism)

    async def infer(eval_case: EvalCase) -> InferenceResult:
        result = InferenceResult(
            app_name=APP_NAME,
            eval_set_id=EVAL_SET_ID,
            eval_case_id=eval_case.eval_id,
            session_id=f"eval_{uuid.uuid4().hex}",
        )
        async with semaphore:
            try:
                result.inferences, measured = await run_live_conversation(
                    runner=runner,
                    user_simulator=user_simulator_provider.provide(eval_case),
                    user_id=USER_ID,
                    session_id=result.session_id,
                    turn_timeout_seconds=live_model_config.timeout_seconds,
                )
                result.status = InferenceStatus.SUCCESS
                measurements[eval_case.eval_id] = measured
            except Exception as e:
                # One broken conversation shouldn't stop the rest of the eval
                result.status = InferenceStatus.FAILURE
                result.error_message = f"{type(e).__name__}: {e}"
        line = f"[live eval] {eval_case.eval_id}: inference {result.status.name}"
        if measured := measurements.get(eval_case.eval_id):
            timing = measured.timing
            line += (
                f" (first speech {format_seconds(timing.first_speech_seconds)},"
                f" result {format_seconds(timing.result_seconds)},"
                f" total {format_seconds(timing.total_seconds)},"
                f" {format_tokens(measured.tokens.total_tokens)} tokens)"
            )
        print(line)
        return result

    inference_results = await asyncio.gather(*(infer(case) for case in eval_cases))

    eval_sets_manager = InMemoryEvalSetsManager()
    eval_sets_manager.create_eval_set(APP_NAME, EVAL_SET_ID)
    for eval_case in eval_cases:
        eval_sets_manager.add_eval_case(APP_NAME, EVAL_SET_ID, eval_case)

    eval_service = LocalEvalService(
        root_agent=root_agent,
        eval_sets_manager=eval_sets_manager,
        metric_evaluator_registry=register_custom_metrics_from_config(eval_config),
        session_service=session_service,
        eval_set_results_manager=LocalEvalSetResultsManager(str(AGENTS_DIR)),
    )
    evaluate_request = EvaluateRequest(
        inference_results=inference_results,
        evaluate_config=EvaluateConfig(
            eval_metrics=get_eval_metrics_from_config(eval_config)
        ),
    )
    async for case_result in eval_service.evaluate(evaluate_request):
        statuses[case_result.eval_id] = case_result.final_eval_status.name

    print(f"\n{EVAL_SET_ID}: {len(eval_cases)} cases")
    for status, count in Counter(statuses.values()).items():
        print(f"  {status}: {count}")

    # These count as FAILED above, but the agent's answer was never graded
    broken = [r for r in inference_results if r.status == InferenceStatus.FAILURE]
    if broken:
        print(f"\n{len(broken)} FAILED because the conversation itself broke:")
        for result in broken:
            print(f"  {result.eval_case_id}: {result.error_message}")

    # Broken conversations weren't measured, so they aren't in the statistics
    if measurements:
        print_statistics_by_category(measurements, categories)
    csv_path = (
        EVAL_HISTORY_DIR / f"{EVAL_SET_ID}_{datetime.now():%Y%m%d_%H%M%S}.timings.csv"
    )
    save_measurements(csv_path, queries, categories, statuses, measurements)
    print(f"\nTime and tokens per query saved to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the live agent.")
    parser.add_argument(
        "--only",
        default="",
        help="Only run scenarios whose starting prompt contains this text.",
    )
    parser.add_argument(
        "--parallelism",
        type=int,
        default=4,
        help="How many live sessions to run at once.",
    )
    args = parser.parse_args()

    load_dotenv(PROJECT_ROOT / ".env")
    asyncio.run(run_eval(args.only, args.parallelism))
