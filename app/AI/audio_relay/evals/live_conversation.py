"""Holds one eval conversation with the live agent.

This replaces ADK's built-in live inference (`live_model_config` with `adk eval` or
`adk web`), which as of ADK 2.11 doesn't work with this agent:
    * It runs every tool call a second time, on top of the live flow running it.
    * It ignores the first turn_complete after a tool call, but Gemini 3.x Live only
      sends one, so the turn never ends and the case times out.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import aclosing

from google.adk import Runner
from google.adk.agents import RunConfig
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.evaluation_generator import EvaluationGenerator
from google.adk.evaluation.simulation.user_simulator import Status, UserSimulator
from google.adk.events import Event
from google.genai import types

from app.AI.audio_relay.evals.navigation_plan import plan_after_tool_responses
from app.AI.audio_relay.evals.report import QueryMeasurements
from app.AI.audio_relay.evals.timing import (
    TimedLiveRequestQueue,
    TurnTimer,
    to_query_timing,
)
from app.AI.audio_relay.evals.token_usage import (
    TokenCounter,
    current_tool_tokens,
    to_query_token_usage,
)
from app.AI.audio_relay.tools import pending_clarifications
from app.AI.full_agent.actions_agent.schema import ClarifyAction


async def read_until_idle(
    live_events: AsyncGenerator[Event, None],
    turn_timer: TurnTimer,
    live_tokens: TokenCounter,
) -> list[Event]:
    """Returns the events up to and including the one where the model is done talking."""
    turn = []
    async for event in live_events:
        turn_timer.event_received(event)
        live_tokens.add(event.usage_metadata)
        turn.append(event)
        # IN_PROGRESS means the model has more to say for this prompt
        if (
            event.turn_complete
            and event.interaction_status != types.InteractionStatus.IN_PROGRESS
        ):
            return turn
    raise RuntimeError("The live session ended before the model finished its turn.")


def to_eval_events(turn: list[Event], invocation_id: str) -> list[Event]:
    """Groups a turn under its own invocation id, with speech as text instead of audio.

    A live session has a single invocation id, but evals need one per user turn.
    """
    eval_events = []
    for event in turn:
        parts = (event.content and event.content.parts) or []
        if event.partial or any(part.inline_data for part in parts):
            continue

        update: dict = {"invocation_id": invocation_id}
        if event.output_transcription and event.output_transcription.text:
            update["content"] = types.Content(
                role="model", parts=[types.Part(text=event.output_transcription.text)]
            )
        eval_events.append(event.model_copy(update=update))
    return eval_events


def update_pending_clarification(
    session_id: str, plan: list[dict]
) -> ClarifyAction | None:
    """Points resolve_clarification at the plan's first clarify, if it has one."""
    pending_clarifications.pop(session_id, None)
    for action in plan:
        if action["cmd"] == "clarify":
            clarification = ClarifyAction.model_validate(action)
            pending_clarifications[session_id] = clarification
            return clarification
    return None


async def run_live_conversation(
    runner: Runner,
    user_simulator: UserSimulator,
    user_id: str,
    session_id: str,
    turn_timeout_seconds: float,
) -> tuple[list[Invocation], QueryMeasurements]:
    """Runs the simulated user against the live agent.

    Returns one invocation per user turn, and the time and tokens the agent took.
    Conversations that run at once must each be in their own asyncio task, and
    count_tool_tokens must have been called for the tools' tokens to be counted.

    The user's messages are sent as text. The voice websocket's part is played only as
    far as asking clarify questions, since those decide what the user says next.
    """
    await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    live_request_queue = TimedLiveRequestQueue()
    # Same as the voice websocket
    run_config = RunConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
    )

    conversation: list[Event] = []
    plan: list[dict] = []
    turn_timers: list[TurnTimer] = []
    live_tokens = TokenCounter()
    tool_tokens = TokenCounter()
    # Has to be set before run_live starts the tasks that the tools run in
    current_tool_tokens.set(tool_tokens)

    try:
        async with aclosing(
            runner.run_live(
                user_id=user_id,
                session_id=session_id,
                live_request_queue=live_request_queue,
                run_config=run_config,
            )
        ) as live_events:
            while True:
                next_message = await user_simulator.get_next_user_message(conversation)
                if (
                    next_message.status != Status.SUCCESS
                    or next_message.user_message is None
                ):
                    break

                invocation_id = Event.new_id()
                conversation.append(
                    Event(
                        author="user",
                        content=next_message.user_message,
                        invocation_id=invocation_id,
                    )
                )

                turn_timer = TurnTimer()
                turn_timers.append(turn_timer)
                live_request_queue.turn_timer = turn_timer

                async with asyncio.timeout(turn_timeout_seconds):
                    live_request_queue.send_content(next_message.user_message)
                    turn = await read_until_idle(live_events, turn_timer, live_tokens)

                    updated_plan = plan_after_tool_responses(
                        plan, [r for e in turn for r in e.get_function_responses()]
                    )
                    if updated_plan is not plan:
                        plan = updated_plan
                        clarification = update_pending_clarification(session_id, plan)
                        if clarification:
                            question = (
                                f"[navigation update] [question] {clarification.prompt}"
                            )
                            live_request_queue.send_content(
                                types.Content(
                                    role="user", parts=[types.Part(text=question)]
                                )
                            )
                            turn += await read_until_idle(
                                live_events, turn_timer, live_tokens
                            )

                conversation.extend(to_eval_events(turn, invocation_id))
    finally:
        live_request_queue.close()
        pending_clarifications.pop(session_id, None)

    return (
        EvaluationGenerator.convert_events_to_eval_invocations(conversation),
        QueryMeasurements(
            timing=to_query_timing(turn_timers),
            tokens=to_query_token_usage(live_tokens, tool_tokens),
        ),
    )
