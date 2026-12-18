import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

# floor_summary.json files written by scripts/summarize_tiles.py, keyed by the
# floor name POIs use in parentName.
FLOOR_1_SUMMARY: Path | None = Path(__file__).parent / "floors" / "floor_summary_1.json"
FLOOR_2_SUMMARY: Path | None = Path(__file__).parent / "floors" / "floor_summary_2.json"
FLOOR_3_SUMMARY: Path | None = Path(__file__).parent / "floors" / "floor_summary_3.json"

FLOOR_SUMMARIES: dict[str, Path | None] = {
    "1st Floor": FLOOR_1_SUMMARY,
    "2nd Floor": FLOOR_2_SUMMARY,
    "3rd Floor": FLOOR_3_SUMMARY,
}

# Numbers missing from the PDF's own text are most likely misreads.
DROP_ROOMS_NOT_IN_PDF_TEXT = True

ILLEGIBLE = "[illegible]"


@dataclass(frozen=True)
class Neighbor:
    number: str
    label: str | None
    separation: str
    side: str
    confirmed_by_both_rooms: bool


@dataclass
class Room:
    number: str
    label: str | None
    size: str | None
    floor: str
    neighbors: list[Neighbor] = field(default_factory=list)


@dataclass
class BuildingLayout:
    rooms_by_number: dict[str, Room]
    rooms_by_floor: dict[str, list[Room]]


def room_key(number: str | None) -> str | None:
    if not number or number.strip() == ILLEGIBLE:
        return None
    return re.sub(r"\s+", "", number).upper()


def read_floor_summary_rooms(floor: str, path: Path) -> list[dict]:
    try:
        summary = json.loads(Path(path).read_text("utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("Skipping layout for %s: cannot read %s (%s)", floor, path, e)
        return []
    return [
        {**room, "floor": floor}
        for page in summary.get("pages", [])
        for room in page.get("rooms", [])
    ]


def is_trusted(room: dict) -> bool:
    return not (DROP_ROOMS_NOT_IN_PDF_TEXT and room.get("in_pdf_text") is False)


def to_neighbor(adjacent: dict, known_rooms: dict[str, dict]) -> Neighbor:
    known = known_rooms.get(room_key(adjacent.get("number")) or "")
    return Neighbor(
        number=adjacent["number"],
        label=known.get("label") if known else None,
        separation=adjacent.get("separation", "wall"),
        side=adjacent.get("side", ""),
        confirmed_by_both_rooms=not adjacent.get("one_sided", False),
    )


def to_room(
    raw: dict, trusted_rooms: dict[str, dict], untrusted_keys: set[str]
) -> Room:
    own_key = room_key(raw["number"])
    neighbors = [
        to_neighbor(adjacent, trusted_rooms)
        for adjacent in raw.get("adjacent", [])
        if room_key(adjacent.get("number")) not in (None, own_key, *untrusted_keys)
    ]
    return Room(
        number=raw["number"],
        label=raw.get("label"),
        size=raw.get("size"),
        floor=raw["floor"],
        neighbors=neighbors,
    )


@lru_cache(maxsize=1)
def load_building_layout() -> BuildingLayout:
    numbered_rooms = [
        (key, room)
        for floor, path in FLOOR_SUMMARIES.items()
        if path is not None
        for room in read_floor_summary_rooms(floor, path)
        if (key := room_key(room.get("number"))) is not None
    ]

    trusted_rooms: dict[str, dict] = {}
    untrusted_keys: set[str] = set()
    for key, room in numbered_rooms:
        if not is_trusted(room):
            untrusted_keys.add(key)
        elif key in trusted_rooms:
            logger.warning(
                "Room %s is listed on two floors; keeping %s",
                key,
                trusted_rooms[key]["floor"],
            )
        else:
            trusted_rooms[key] = room

    rooms_by_number = {
        key: to_room(raw, trusted_rooms, untrusted_keys)
        for key, raw in trusted_rooms.items()
    }
    rooms_by_floor: dict[str, list[Room]] = {}
    for room in sorted(rooms_by_number.values(), key=lambda r: r.number):
        rooms_by_floor.setdefault(room.floor, []).append(room)

    logger.info(
        "Loaded building layout: %d rooms on %d floor(s), %d dropped as likely misreads",
        len(rooms_by_number),
        len(rooms_by_floor),
        len(untrusted_keys),
    )
    return BuildingLayout(rooms_by_number, rooms_by_floor)
