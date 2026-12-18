# /// script
# requires-python = ">=3.11"
# dependencies = ["ollama>=0.6", "pydantic>=2"]
# ///
"""Has a local vision model (Ollama) describe every blueprint tile, then merges the results per page.

Run tile_blueprints.py first; this reads the "<file name>_tiles" folders it creates. For each tile the
model gets the page's overview image (for context) and the tile itself, and returns the rooms/sections
it sees as JSON. Ollama is given the JSON schema, so replies always have the right shape.

Writes into each tiles folder:
  - summaries/<tile name>.json: the model's reading of one tile. Tiles that already have a summary
    are skipped on later runs, unless the tile changed or --force is given, so an interrupted run
    can simply be restarted.
  - floor_summary.json: rooms merged across tiles, one entry per page, with checks:
      * "one_sided" on an adjacency the other room doesn't confirm
      * "in_pdf_text": false on a room number missing from the PDF's own text (likely misread)
      * "conflicts" where tiles disagree about a room's label or size
      * "access_problems": rooms with no door/opening, or only reachable through another
        non-corridor room
      * "walkable_areas": groups of rooms connected by doors/openings (more than one means
        part of the floor can't be reached from the rest)
    Rooms numbered like 31T1, 32M2 or 31C1 are left out of floor_summary.json, including as neighbors.

Everything stays on this machine: images go only to the Ollama server at OLLAMA_HOST.

Usage:
    uv run scripts/summarize_tiles.py path/to/floor1_tiles
    uv run scripts/summarize_tiles.py path/to/*_tiles --model qwen3-vl:8b --num-ctx 32768
    uv run scripts/summarize_tiles.py floor2_tiles --floor "Floor 2" --force
"""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

# pyrefly: ignore [missing-import]
from ollama import Client
from pydantic import BaseModel, ValidationError

MANIFEST_NAME = "manifest.json"
SUMMARY_DIR = "summaries"
FLOOR_SUMMARY_NAME = "floor_summary.json"
ILLEGIBLE = "[illegible]"
SKIPPED_ROOM_NUMBERS = re.compile(r"^\d{2}[TMCL]\d$")

Side = Literal["top", "bottom", "left", "right"]


# ---------------------------------------------------------------------------
# What the model returns for one tile (also sent to Ollama as the JSON schema)
# ---------------------------------------------------------------------------
class Neighbor(BaseModel):
    number: str | None
    separation: Literal["wall", "door", "open"]
    side: Side


class Section(BaseModel):
    number: str | None
    label: str | None
    size: str | None
    partial: bool
    cut_edges: list[Side]
    adjacent: list[Neighbor]


class TileReading(BaseModel):
    sections: list[Section]


# Placeholders: {floor}, {chunk}, {position}. Filled with str.replace, so JSON braces are safe.
DEFAULT_PROMPT = """You are reading part of an architectural floor plan.
Floor: {floor}
You are given two images:
  1. An overview of the whole floor, at low resolution. Use it only to understand the overall
     layout; do not read text from it.
  2. One tile of the floor at high resolution: {chunk}, {position}.
Describe only what is in the tile (image 2).

TASK
Find every room or section shown in the tile and describe it as structured JSON.

WHAT A ROOM/SECTION IS
- An area enclosed by boundary lines, usually marked with a number. Corridors, lobbies,
  stairwells, elevators and shafts count as sections too.
- Not sections: the legend, title block, notes, north arrow, scale bar, dimension strings.

READING THE TEXT
- number: the room/section number, copied exactly as written. If the section has no number,
  use null.
- label: the name written directly under the number. Many sections have no label; use null.
  Never invent a label from the room's shape or contents.
- size: the text written directly under the label, copied exactly as written including units.
  Do not calculate or convert. Use null if absent.
- If text is present but you cannot read it reliably, write "[illegible]". Do not guess.

READING THE LINES
- Wall: a double line, often filled or hatched.
- Logical boundary: a single line separating two areas with no wall.
- Door: a gap in a wall, usually with a quarter-circle arc showing the door swing.
- Ignore lines that are not boundaries: dimension lines (with arrows or ticks and numbers),
  furniture, fixtures, casework, grid lines and hatching inside a room.

ADJACENCY
- Two sections are adjacent only if they share a boundary line. Sections that only touch at a
  corner, or that face each other across a corridor, are NOT adjacent; the corridor itself is
  adjacent to each of them.
- For each neighbor record:
  - number: the neighbor's number (null if it has none)
  - separation: how you get from this section to the neighbor:
      "wall": a solid wall with no way through
      "door": a doorway in the wall (gap with a door-swing arc)
      "open": no barrier: a single line marking a logical boundary, or a gap in the wall
              with no door
  - side: which side of this section the neighbor is on: "top", "bottom", "left" or "right"
- If a section continues past the edge of the tile, set partial to true and list those edges in
  cut_edges. Do not guess neighbors you cannot see.

OUTPUT
Return only JSON in this shape, with no explanations:
{"sections": [{"number": <string or null>, "label": <string or null>, "size": <string or null>,
  "partial": <true/false>, "cut_edges": [<edges>],
  "adjacent": [{"number": <string or null>, "separation": <"wall"/"door"/"open">,
                "side": <"top"/"bottom"/"left"/"right">}]}]}
Include every section you can see in the tile, including unnumbered and partial ones."""


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------
def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe_position(tile: dict, grid: list[int]) -> str:
    rows, cols = grid
    if rows == 1 and cols == 1:
        return "which shows the whole floor"
    x0, y0, x1, y1 = (round(v * 100) for v in tile["box"])
    return (
        f"row {tile['row']} of {rows}, column {tile['col']} of {cols} "
        f"(covering {x0}-{x1}% of the floor's width and {y0}-{y1}% of its height; "
        f"neighboring tiles overlap it)"
    )


def build_prompt(template: str, floor: str, chunk: str, position: str) -> str:
    return (
        template.replace("{floor}", floor)
        .replace("{chunk}", chunk)
        .replace("{position}", position)
    )


def read_tile(
    client: Client,
    args: argparse.Namespace,
    prompt: str,
    images: list[Path],
) -> TileReading:
    """Asks the model about one tile, retrying when the reply doesn't validate."""
    options = {"temperature": args.temperature, "num_ctx": args.num_ctx}
    extra = {} if args.think is None else {"think": args.think}
    last_error: Exception | None = None
    for attempt in range(1, args.retries + 2):
        response = client.chat(
            model=args.model,
            messages=[
                {"role": "user", "content": prompt, "images": [str(p) for p in images]}
            ],
            format=TileReading.model_json_schema(),
            options=options,
            **extra,
        )
        content = response["message"]["content"] or ""
        try:
            return TileReading.model_validate_json(content)
        except ValidationError as e:
            last_error = e
            print(
                f"    reply did not validate (attempt {attempt}): {e.error_count()} errors"
            )
    raise RuntimeError(
        f"no valid reply after {args.retries + 1} attempts: {last_error}"
    )


def summarize_folder(
    client: Client, args: argparse.Namespace, folder: Path, template: str
):
    manifest = json.loads((folder / MANIFEST_NAME).read_text("utf-8"))
    summary_dir = folder / SUMMARY_DIR
    summary_dir.mkdir(exist_ok=True)
    base_floor = args.floor or Path(manifest["source"]).stem
    multi_page = len(manifest["pages"]) > 1
    # A changed prompt means saved readings are out of date.
    prompt_hash = hashlib.sha256(template.encode("utf-8")).hexdigest()

    readings_by_page = {}
    failures = 0
    skipped = []
    for page in manifest["pages"]:
        floor = f"{base_floor} (page {page['page']})" if multi_page else base_floor
        overview = folder / page["overview"]
        use_overview = not args.no_overview and overview.is_file()
        if not args.no_overview and not overview.is_file():
            print(f"  {page['overview']} not found; sending tiles without it")
        readings = []
        for tile in page["tiles"]:
            tile_path = folder / tile["file"]
            # Tiles can be deleted on purpose (e.g. ones with no rooms); just leave them out.
            if not tile_path.is_file():
                skipped.append(tile["file"])
                continue
            out_path = summary_dir / f"{tile_path.stem}.json"
            tile_hash = sha256(tile_path)

            if out_path.is_file() and not args.force:
                saved = json.loads(out_path.read_text("utf-8"))
                if (
                    saved.get("tile_sha256") == tile_hash
                    and saved.get("model") == args.model
                    and saved.get("prompt_sha256") == prompt_hash
                ):
                    readings.append(
                        (tile, TileReading.model_validate(saved["reading"]))
                    )
                    continue

            print(f"  {tile['file']} ...", flush=True)
            prompt = build_prompt(
                template, floor, tile["file"], describe_position(tile, page["grid"])
            )
            images = [overview, tile_path] if use_overview else [tile_path]
            try:
                reading = read_tile(client, args, prompt, images)
            except (
                Exception
            ) as e:  # keep going; the tile is reported and retried next run
                failures += 1
                print(f"    FAILED: {e}", file=sys.stderr)
                continue

            out_path.write_text(
                json.dumps(
                    {
                        "tile": tile["file"],
                        "tile_sha256": tile_hash,
                        "model": args.model,
                        "prompt_sha256": prompt_hash,
                        "reading": reading.model_dump(),
                    },
                    indent=1,
                ),
                "utf-8",
            )
            readings.append((tile, reading))
        readings_by_page[page["page"]] = (floor, page, readings)

    floor_summary = {
        "source": manifest["source"],
        "model": args.model,
        "failed_tiles": failures,
        # Listed in the manifest but not on disk, so not read
        "skipped_tiles": skipped,
        "pages": [
            merge_page(floor, page, readings)
            for floor, page, readings in readings_by_page.values()
        ],
    }
    (folder / FLOOR_SUMMARY_NAME).write_text(
        json.dumps(floor_summary, indent=1), "utf-8"
    )
    return floor_summary


# ---------------------------------------------------------------------------
# Merging tiles into one page
# ---------------------------------------------------------------------------
def normalize(number: str | None) -> str | None:
    """Key used to match the same room across tiles: no spaces, upper case."""
    if not number or number.strip() == ILLEGIBLE:
        return None
    return re.sub(r"\s+", "", number).upper()


def is_skipped_room(key: str) -> bool:
    return bool(SKIPPED_ROOM_NUMBERS.match(key))


def pick(values: list[str | None]) -> tuple[str | None, list[str]]:
    """Most common non-empty value, plus every distinct value if tiles disagree."""
    counts = Counter(v for v in values if v and v != ILLEGIBLE)
    if not counts:
        return (ILLEGIBLE if ILLEGIBLE in values else None), []
    best = counts.most_common(1)[0][0]
    return best, sorted(counts) if len(counts) > 1 else []


def merge_page(
    floor: str, page: dict, readings: list[tuple[dict, TileReading]]
) -> dict:
    pdf_words = {normalize(w) for w in page.get("words", [])} - {None}
    observations: dict[str, list[tuple[str, Section]]] = defaultdict(list)
    unnumbered = []

    for tile, reading in readings:
        for section in reading.sections:
            key = normalize(section.number)
            if key is None:
                unnumbered.append({"tile": tile["file"], **section.model_dump()})
            elif not is_skipped_room(key):
                observations[key].append((tile["file"], section))

    rooms: dict[str, dict] = {}
    for key, seen in observations.items():
        # Prefer readings where the room was whole; fall back to partial ones.
        whole = [s for _, s in seen if not s.partial] or [s for _, s in seen]
        label, label_conflicts = pick([s.label for s in whole])
        size, size_conflicts = pick([s.size for s in whole])
        number, _ = pick([s.number for s in whole])

        neighbors: dict[str, dict] = {}
        for _, section in seen:
            for n in section.adjacent:
                n_key = normalize(n.number)
                if n_key is None or n_key == key or is_skipped_room(n_key):
                    continue
                entry = neighbors.setdefault(
                    n_key,
                    {"number": n.number, "separations": Counter(), "sides": Counter()},
                )
                entry["separations"][n.separation] += 1
                entry["sides"][n.side] += 1

        rooms[key] = {
            "number": number,
            "label": label,
            "size": size,
            "tiles": sorted({t for t, _ in seen}),
            "only_seen_partial": all(s.partial for _, s in seen),
            "in_pdf_text": (key in pdf_words) if pdf_words else None,
            "conflicts": {
                k: v
                for k, v in (("label", label_conflicts), ("size", size_conflicts))
                if v
            },
            "_neighbors": neighbors,
        }

    neighbor_keys = {key: set(room["_neighbors"]) for key, room in rooms.items()}
    for key, room in rooms.items():
        adjacent = []
        for n_key, entry in room.pop("_neighbors").items():
            found = n_key in rooms
            adjacent.append(
                {
                    "number": entry["number"],
                    # most frequently reported value across tiles
                    "separation": entry["separations"].most_common(1)[0][0],
                    "side": entry["sides"].most_common(1)[0][0],
                    "neighbor_found": found,
                    # the neighbor exists but never listed this room back
                    "one_sided": found and key not in neighbor_keys[n_key],
                }
            )
        room["adjacent"] = adjacent

    walkable = walkable_links(rooms)
    return {
        "floor": floor,
        "page": page["page"],
        "pdf_has_text_layer": bool(pdf_words),
        "rooms": sorted(rooms.values(), key=lambda r: r["number"] or ""),
        "unnumbered_sections": unnumbered,
        "access_problems": access_problems(rooms, walkable),
        "walkable_areas": walkable_areas(rooms, walkable),
    }


# ---------------------------------------------------------------------------
# Checks for route planning
# ---------------------------------------------------------------------------
CIRCULATION_WORDS = ("CORRIDOR", "ATRIUM", "CIR", "LOBBY", "HALL", "VESTIBULE")


def is_circulation(room: dict) -> bool:
    label = (room["label"] or "").upper()
    return any(word in label for word in CIRCULATION_WORDS)


def walkable_links(rooms: dict[str, dict]) -> dict[str, set[str]]:
    """Room key -> keys reachable through a door or opening, counting a link reported by either side."""
    links: dict[str, set[str]] = defaultdict(set)
    for key, room in rooms.items():
        for n in room["adjacent"]:
            n_key = normalize(n["number"])
            if n_key and n["separation"] in ("door", "open"):
                links[key].add(n_key)
                links[n_key].add(key)
    return links


def access_problems(
    rooms: dict[str, dict], walkable: dict[str, set[str]]
) -> list[dict]:
    """Rooms a route planner couldn't get into: no door or opening at all, or only through
    another room that isn't a corridor or atrium."""
    problems = []
    for key, room in sorted(rooms.items()):
        if is_circulation(room):
            continue
        ways_in = walkable[key]
        if not ways_in:
            problem = "no door or opening"
        elif not any(n in rooms and is_circulation(rooms[n]) for n in ways_in):
            through = sorted(rooms[n]["number"] if n in rooms else n for n in ways_in)
            problem = f"only reachable through {', '.join(through)}"
        else:
            continue
        problems.append(
            {"number": room["number"], "label": room["label"], "problem": problem}
        )
    return problems


def walkable_areas(
    rooms: dict[str, dict], walkable: dict[str, set[str]]
) -> list[list[str]]:
    """Groups of rooms connected by doors and openings. More than one group means part of the
    floor can't be walked to from the rest. Rooms with no way in are left out; access_problems
    lists those."""
    seen: set[str] = set()
    areas = []
    for start in rooms:
        if start in seen or not walkable[start]:
            continue
        seen.add(start)
        stack, area = [start], []
        while stack:
            key = stack.pop()
            area.append(rooms[key]["number"])
            for n in walkable[key]:
                if n in rooms and n not in seen:
                    seen.add(n)
                    stack.append(n)
        areas.append(sorted(area))
    return sorted(areas, key=len, reverse=True)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def parse_think(value: str):
    if value.lower() in ("true", "false"):
        return value.lower() == "true"
    if value in ("low", "medium", "high"):
        return value
    raise argparse.ArgumentTypeError("use true, false, low, medium or high")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "folders", nargs="+", type=Path, help="tiles folders from tile_blueprints.py"
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("VLM_MODEL", "gemma4:31b"),
        help="Ollama vision model (default: $VLM_MODEL or gemma4:31b)",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", "localhost:11434"),
        help="Ollama server (default: $OLLAMA_HOST or localhost:11434)",
    )
    parser.add_argument(
        "--floor",
        help="floor name used in the prompt (default: the source file's name)",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=32768,
        help="context window in tokens; too small silently cuts off images (default: 32768)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="(default: 0)")
    parser.add_argument(
        "--think",
        type=parse_think,
        default=None,
        help="thinking for models that support it: true, false, low, medium or high "
        "(default: the model's own default)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="retries per tile on an invalid reply (default: 2)",
    )
    parser.add_argument(
        "--no-overview",
        action="store_true",
        help="send only the tile, not the page overview",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="use this prompt instead of the built-in one; may use {floor}, {chunk}, {position}",
    )
    parser.add_argument(
        "--force", action="store_true", help="re-read tiles that already have a summary"
    )
    args = parser.parse_args()

    template = (
        args.prompt_file.read_text("utf-8") if args.prompt_file else DEFAULT_PROMPT
    )
    host = (
        args.host
        if args.host.startswith(("http://", "https://"))
        else f"http://{args.host}"
    )
    client = Client(host=host)

    for folder in args.folders:
        if not (folder / MANIFEST_NAME).is_file():
            print(
                f"Skipping {folder}: no {MANIFEST_NAME} (run tile_blueprints.py first)"
            )
            continue
        print(f"{folder}:")
        summary = summarize_folder(client, args, folder, template)
        for page in summary["pages"]:
            rooms = page["rooms"]
            print(
                f"  {page['floor']}: {len(rooms)} rooms, "
                f"{len(page['unnumbered_sections'])} unnumbered sections, "
                f"{sum(r['in_pdf_text'] is False for r in rooms)} not in PDF text, "
                f"{sum(a['one_sided'] for r in rooms for a in r['adjacent'])} one-sided adjacencies"
            )
            print(
                f"  {len(page['access_problems'])} rooms with no proper way in, "
                f"{len(page['walkable_areas'])} separate walkable areas"
            )
            for problem in page["access_problems"]:
                print(
                    f"    {problem['number']} ({problem['label']}): {problem['problem']}"
                )
        if summary["skipped_tiles"]:
            print(f"  skipped {len(summary['skipped_tiles'])} missing tile(s)")
        if summary["failed_tiles"]:
            print(f"  {summary['failed_tiles']} tile(s) failed; re-run to retry them")
        print(f"  -> {folder / FLOOR_SUMMARY_NAME}")


if __name__ == "__main__":
    main()
