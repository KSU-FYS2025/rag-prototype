"""Runs the full_agent eval scenarios against the live agent.

From the project root:
    uv run python -m app.AI.audio_relay.evals.run_eval
    uv run python -m app.AI.audio_relay.evals.run_eval --only "Room 2224"

Results are saved to app/AI/audio_relay/.adk/eval_history, like `adk eval` does.
"""

import argparse
import asyncio
import re
import uuid
from collections import Counter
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

APP_NAME = "audio_relay"
USER_ID = "user"
EVAL_SET_ID = "audio_relay_excel_scenarios"

# run_eval.py -> evals -> audio_relay -> AI -> app -> project root
AGENTS_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[4]
CONFIG_PATH = Path(__file__).with_name("test_config.json")
# Shared with the text agent's eval so that both answer the same queries
SCENARIOS_PATH = AGENTS_DIR / "full_agent" / "evals" / "excel_scenarios.json"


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


async def run_eval(only: str, parallelism: int) -> None:
    eval_cases = load_eval_cases(only)
    if not eval_cases:
        raise SystemExit(f"No scenario's starting prompt contains {only!r}.")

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
                result.inferences = await run_live_conversation(
                    runner=runner,
                    user_simulator=user_simulator_provider.provide(eval_case),
                    user_id=USER_ID,
                    session_id=result.session_id,
                    turn_timeout_seconds=live_model_config.timeout_seconds,
                )
                result.status = InferenceStatus.SUCCESS
            except Exception as e:
                # One broken conversation shouldn't stop the rest of the eval
                result.status = InferenceStatus.FAILURE
                result.error_message = f"{type(e).__name__}: {e}"
        print(f"[live eval] {eval_case.eval_id}: inference {result.status.name}")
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
    statuses = Counter()
    async for case_result in eval_service.evaluate(evaluate_request):
        statuses[case_result.final_eval_status.name] += 1

    print(f"\n{EVAL_SET_ID}: {len(eval_cases)} cases")
    for status, count in statuses.items():
        print(f"  {status}: {count}")

    # These count as FAILED above, but the agent's answer was never graded
    broken = [r for r in inference_results if r.status == InferenceStatus.FAILURE]
    if broken:
        print(f"\n{len(broken)} FAILED because the conversation itself broke:")
        for result in broken:
            print(f"  {result.eval_case_id}: {result.error_message}")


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
