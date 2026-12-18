from collections import defaultdict
from functools import lru_cache
from typing import Any, Mapping

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools import ToolContext

from app.AI.full_agent.agent_builder import shared_instruction_provider
from app.AI.full_agent.triage_agent.blueprint_layout import (
    Room,
    load_building_layout,
    room_key,
)

LOOKED_UP_ROOMS_STATE_KEY = "looked_up_rooms"
MAX_REMEMBERED_ROOMS = 30
MAX_ROOMS_PER_LISTING = 25


def room_summary(room: Room) -> dict[str, Any]:
    summary = {"number": room.number, "label": room.label, "floor": room.floor}
    if room.size:
        summary["size"] = room.size
    return summary


def room_with_neighbors(room: Room) -> dict[str, Any]:
    return {
        **room_summary(room),
        "neighbors": [
            {
                "number": n.number,
                "label": n.label,
                "separation": n.separation,
                "side": n.side,
                **({} if n.confirmed_by_both_rooms else {"unconfirmed": True}),
            }
            for n in room.neighbors
        ],
    }


def remember_looked_up_rooms(tool_context: ToolContext, rooms: list[Room]) -> None:
    remembered = dict(tool_context.state.get(LOOKED_UP_ROOMS_STATE_KEY) or {})
    for room in rooms:
        remembered.pop(room.number, None)
        remembered[room.number] = f"{room.label or 'unlabeled'}, {room.floor}"
    newest = list(remembered.items())[-MAX_REMEMBERED_ROOMS:]
    tool_context.state[LOOKED_UP_ROOMS_STATE_KEY] = dict(newest)


def rooms_by_numbers(numbers: list[str]) -> tuple[list[Room], list[str]]:
    layout = load_building_layout()
    found = [layout.rooms_by_number[k] for n in numbers if (k := room_key(n)) in layout.rooms_by_number]
    not_found = [n for n in numbers if room_key(n) not in layout.rooms_by_number]
    return found, not_found


def rooms_matching(floor: str | None, label: str | None) -> list[Room] | str:
    layout = load_building_layout()
    rooms = list(layout.rooms_by_number.values())
    if floor:
        matching_floor = next((f for f in layout.rooms_by_floor if f.lower() == floor.strip().lower()), None)
        if matching_floor is None:
            return f"Unknown floor '{floor}'. Floors: {', '.join(layout.rooms_by_floor)}"
        rooms = layout.rooms_by_floor[matching_floor]
    if label:
        wanted = label.strip().lower()
        rooms = [r for r in rooms if r.label and wanted in r.label.lower()]
    return rooms


def get_layout(
    tool_context: ToolContext,
    room_numbers: list[str] | None = None,
    floor: str | None = None,
    label: str | None = None,
) -> dict:
    """Looks up rooms in the building layout. Use only for how rooms relate ("next to", "off this corridor").

    Args:
        room_numbers: Rooms to return with their neighbors. Ask for all you need in one call.
        floor: Lists rooms on this floor, e.g. "3rd Floor" (without neighbors).
        label: Lists rooms whose label contains this text, e.g. "office" (without neighbors).

    Returns:
        "rooms". A neighbor's separation "door" or "open" is walkable, "wall" is not.
    """
    if room_numbers:
        found, not_found = rooms_by_numbers(room_numbers)
        remember_looked_up_rooms(tool_context, found)
        result: dict[str, Any] = {"rooms": [room_with_neighbors(r) for r in found]}
        if not_found:
            result["not_found"] = not_found
        return result

    if not floor and not label:
        return {"error": "Pass room_numbers, or floor and/or label."}

    matches = rooms_matching(floor, label)
    if isinstance(matches, str):
        return {"error": matches}
    shown = matches[:MAX_ROOMS_PER_LISTING]
    remember_looked_up_rooms(tool_context, shown)
    result = {"rooms": [room_summary(r) for r in shown]}
    if len(matches) > len(shown):
        result["more"] = len(matches) - len(shown)
    return result


@lru_cache(maxsize=1)
def room_index_by_floor_and_label() -> str:
    lines = []
    for floor, rooms in load_building_layout().rooms_by_floor.items():
        numbers_by_label: dict[str, list[str]] = defaultdict(list)
        for room in rooms:
            numbers_by_label[(room.label or "UNLABELED").upper()].append(room.number)
        groups = "; ".join(f"{label}: {', '.join(numbers)}" for label, numbers in sorted(numbers_by_label.items()))
        lines.append(f"- {floor}: {groups}")
    return "\n".join(lines)


def building_layout_prompt(state: Mapping[str, Any]) -> str:
    index = room_index_by_floor_and_label()
    if not index:
        return ""
    prompt = f"BUILDING LAYOUT\nRooms from the building's floor plans, by floor and label:\n{index}"
    looked_up = state.get(LOOKED_UP_ROOMS_STATE_KEY)
    if looked_up:
        prompt += "\nRooms already looked up in this conversation: " + "; ".join(
            f"{number} ({info})" for number, info in looked_up.items()
        )
    return prompt


async def triage_instruction_provider(context: ReadonlyContext) -> str:
    instructions = await shared_instruction_provider(context)
    # Appended after state injection so braces in room labels aren't read as placeholders.
    layout_prompt = building_layout_prompt(context.state)
    return f"{instructions}\n\n{layout_prompt}" if layout_prompt else instructions
