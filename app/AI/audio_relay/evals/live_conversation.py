"""Holds one eval conversation with the live agent.

This replaces ADK's built-in live inference (`live_model_config` with `adk eval` or
`adk web`), which as of ADK 2.11 runs every tool call a second time, on top of the live
flow running it.
"""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager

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


# How long the model may stay silent after a tool result before its turn counts as over
SILENT_REPLY_SECONDS = 15


@asynccontextmanager
async def read_in_background(
    live_events: AsyncGenerator[Event, None],
) -> AsyncIterator[asyncio.Queue[Event]]:
    """Yields a queue that the live session's events are put in as they arrive.

    Waiting on the queue can time out, while cancelling a read of live_events itself
    would end the session. The queue shuts down when the session ends.
    """
    events: asyncio.Queue[Event] = asyncio.Queue()
    session_errors: list[Exception] = []

    async def read() -> None:
        try:
            async with aclosing(live_events):
                async for event in live_events:
                    events.put_nowait(event)
        except Exception as e:
            session_errors.append(e)
        finally:
            events.shutdown()

    reader = asyncio.create_task(read())
    try:
        yield events
    except asyncio.QueueShutDown:
        if session_errors:
            raise session_errors[0]
        raise RuntimeError("The live session ended before the model finished its turn.")
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)


def has_speech(event: Event) -> bool:
    parts = (event.content and event.content.parts) or []
    return any(part.inline_data for part in parts) or bool(
        event.output_transcription and event.output_transcription.text
    )


async def read_until_idle(
    live_events: asyncio.Queue[Event],
    turn_timer: TurnTimer,
    live_tokens: TokenCounter,
) -> list[Event]:
    """Returns the events up to and including the one where the model is done talking.

    Calling a tool ends the model's turn, and its reply to the result is another turn.
    The first turn_complete usually arrives while the tool is still running, so ADK hands
    it over right after the result. It doesn't mean that the model is done.
    """
    turn = []
    # A tool result was sent, and the model hasn't said or done anything since
    reply_pending = False
    tool_call_turn_ended = False

    while True:
        can_stay_silent = reply_pending and tool_call_turn_ended
        try:
            async with asyncio.timeout(
                SILENT_REPLY_SECONDS if can_stay_silent else None
            ):
                event = await live_events.get()
        except TimeoutError:
            return turn

        turn_timer.event_received(event)
        live_tokens.add(event.usage_metadata)
        turn.append(event)

        if event.get_function_responses():
            reply_pending = True
            tool_call_turn_ended = False
        elif event.get_function_calls() or has_speech(event):
            reply_pending = False

        # IN_PROGRESS means the model has more to say for this prompt
        if (
            event.turn_complete
            and event.interaction_status != types.InteractionStatus.IN_PROGRESS
        ):
            if not reply_pending or tool_call_turn_ended:
                return turn
            tool_call_turn_ended = True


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
    # Has to be set before the live session's tasks start, since the tools run in them
    current_tool_tokens.set(tool_tokens)

    try:
        async with read_in_background(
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
