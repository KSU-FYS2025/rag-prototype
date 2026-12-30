"""The full_agent `subquery_correctness` metric, adapted to the live agent.

The text workflow's final response is its action list. The live agent's final
response is speech, and its actions are only in its tool responses. This puts the
actions where the text judge looks for them, so both agents are graded the same way.
"""

import json
from typing import Optional

from google.adk.evaluation.eval_case import (
    ConversationScenario,
    Invocation,
    get_all_tool_responses,
)
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.evaluator import EvaluationResult
from google.genai import types

from app.AI.audio_relay.evals.navigation_plan import plan_after_tool_responses
from app.AI.full_agent.evals.judge import subquery_correctness


def with_actions_as_final_response(invocations: list[Invocation]) -> list[Invocation]:
    """Replaces the speech of every turn that changed the plan with the plan's actions."""
    plan: list[dict] = []
    converted = []
    for invocation in invocations:
        updated_plan = plan_after_tool_responses(
            plan, get_all_tool_responses(invocation.intermediate_data)
        )
        if updated_plan is not plan:
            invocation = invocation.model_copy(
                update={
                    "final_response": types.Content(
                        role="model",
                        parts=[types.Part(text=json.dumps({"actions": updated_plan}))],
                    )
                }
            )
        plan = updated_plan
        converted.append(invocation)
    return converted


async def live_subquery_correctness(
    eval_metric: EvalMetric,
    actual_invocations: list[Invocation],
    expected_invocations: Optional[list[Invocation]] = None,
    conversation_scenario: Optional[ConversationScenario] = None,
) -> EvaluationResult:
    return await subquery_correctness(
        eval_metric,
        with_actions_as_final_response(actual_invocations),
        expected_invocations,
        conversation_scenario,
    )
