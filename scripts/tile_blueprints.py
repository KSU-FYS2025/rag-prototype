# /// script
# requires-python = ">=3.11"
# dependencies = ["pymupdf", "pillow"]
# ///
"""Splits blueprint PDFs (and images) into overlapping tiles for a vision model.

Each input file gets its own folder next to it, named "<file name>_tiles", containing:
  - one PNG per tile, named "page<p>_r<row>c<col>.png" (images: "r<row>c<col>.png")
  - one low-resolution overview of the whole page, "page<p>_overview.png" (images: "overview.png")
  - manifest.json: every tile's grid position and where it sits on the page, plus the page's
    PDF text (empty for scanned PDFs), which summarize_tiles.py uses to check room numbers

PDF pages are rendered at the given zoom (3 = 300%, like a PDF viewer at 300%). Images are tiled at
their own resolution. Every tile has the same aspect ratio as its page or image, and no tile's longer
side exceeds --tile-size, overlap included, so set it to your vision model's maximum image size;
anything larger is scaled down again by the model, losing the detail the zoom added. Neighboring
tiles overlap by --overlap of a tile's size, so rooms cut by one tile's edge appear whole in the next
(as long as a room is smaller than the overlap band plus a tile).

With no arguments, it tiles every PDF in the folder this script is in, wherever it is run from, so
it can be copied next to the blueprints and run there. A folder argument tiles every PDF directly
inside it (not in subfolders). Images are only tiled when named directly. Re-running replaces the
tiles, overviews and manifest from the previous run in that folder; other files are left alone.

Usage:
    uv run path/to/blueprints/tile_blueprints.py   (tiles the PDFs next to the script)
    uv run scripts/tile_blueprints.py path/to/folder --zoom 3 --tile-size 1600 --overlap 0.15
    uv run scripts/tile_blueprints.py blueprint.pdf scan.png --overview-size 1024
"""

import argparse
import json
import math
import re
from pathlib import Path

# pyrefly: ignore [missing-import]
import fitz
from PIL import Image

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MANIFEST_NAME = "manifest.json"
# Default input: the folder containing this script, not the folder it is run from.
SCRIPT_DIR = Path(__file__).resolve().parent
# Files this script writes; only these are removed when re-tiling a folder.
GENERATED_FILES = re.compile(
    r"^(page\d+_)?(r\d+c\d+|overview)\.png$|^" + re.escape(MANIFEST_NAME) + "$"
)

# Blueprints are large; without this Pillow refuses big images as a safety measure.
Image.MAX_IMAGE_PIXELS = None


def grid_size(length: float, tile_size: float, overlap: float) -> int:
    """Smallest n where n tiles overlapping by `overlap` cover `length` with tiles <= tile_size.

    n tiles of size t with overlap o cover t * (n - (n - 1) * o), so t <= tile_size needs
    n >= (length / tile_size - o) / (1 - o).
    """
    if length <= tile_size:
        return 1
    return max(1, math.ceil((length / tile_size - overlap) / (1 - overlap)))


def tile_boxes(width: float, height: float, tile_size: float, overlap: float):
    """Yields (row, column, (x0, y0, x1, y1)) for an n x n grid of equal, overlapping tiles.

    Using the same number of rows and columns keeps every tile at the page's aspect ratio.
    n is the smallest grid whose tiles, overlap included, have a longer side of at most
    tile_size. Neighboring tiles share exactly `overlap` of a tile's width or height.
    """
    n = grid_size(max(width, height), tile_size, overlap)
    if n == 1:
        yield 1, 1, (0, 0, width, height)
        return

    tile_w = width / (n - (n - 1) * overlap)
    tile_h = height / (n - (n - 1) * overlap)
    step_w = tile_w * (1 - overlap)
    step_h = tile_h * (1 - overlap)
    for row in range(n):
        for col in range(n):
            x0 = col * step_w
            y0 = row * step_h
            # min() guards the last tile against floating-point overshoot
            yield (
                row + 1,
                col + 1,
                (x0, y0, min(width, x0 + tile_w), min(height, y0 + tile_h)),
            )


def page_words(page) -> list[str]:
    """Distinct words in the page's text layer, empty for scanned (image-only) pages."""
    return sorted({w[4] for w in page.get_text("words") if w[4].strip()})


def tile_pdf(
    path: Path,
    out_dir: Path,
    zoom: float,
    tile_size: int,
    overlap: float,
    overview_size: int,
) -> dict:
    pages = []
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            rect = page.rect

            overview_name = f"page{page_num}_overview.png"
            overview_zoom = min(zoom, overview_size / max(rect.width, rect.height))
            page.get_pixmap(matrix=fitz.Matrix(overview_zoom, overview_zoom)).save(
                out_dir / overview_name
            )

            tiles = []
            # tile_size is in output pixels; the page is measured in PDF points
            boxes = list(tile_boxes(rect.width, rect.height, tile_size / zoom, overlap))
            grid = boxes[-1][0]
            for row, col, (x0, y0, x1, y1) in boxes:
                clip = fitz.Rect(rect.x0 + x0, rect.y0 + y0, rect.x0 + x1, rect.y0 + y1)
                pixmap = page.get_pixmap(matrix=matrix, clip=clip)
                name = f"page{page_num}_r{row}c{col}.png"
                pixmap.save(out_dir / name)
                tiles.append(
                    {
                        "file": name,
                        "row": row,
                        "col": col,
                        # position on the page as fractions of its width/height
                        "box": [
                            x0 / rect.width,
                            y0 / rect.height,
                            x1 / rect.width,
                            y1 / rect.height,
                        ],
                        "pixels": [pixmap.width, pixmap.height],
                    }
                )

            words = page_words(page)
            pages.append(
                {
                    "page": page_num,
                    "grid": [grid, grid],
                    "overview": overview_name,
                    "has_text_layer": bool(words),
                    "words": words,
                    "tiles": tiles,
                }
            )
    return {"source": path.name, "zoom": zoom, "pages": pages}


def tile_image(
    path: Path, out_dir: Path, tile_size: int, overlap: float, overview_size: int
) -> dict:
    tiles = []
    with Image.open(path) as image:
        if image.mode not in ("RGB", "RGBA", "L", "LA"):
            # PNG can't store CMYK, which some scanned or printed images use
            image = image.convert("RGB")

        overview = image.copy()
        overview.thumbnail((overview_size, overview_size))
        overview.save(out_dir / "overview.png")

        boxes = list(tile_boxes(image.width, image.height, tile_size, overlap))
        grid = boxes[-1][0]
        for row, col, (x0, y0, x1, y1) in boxes:
            tile = image.crop((round(x0), round(y0), round(x1), round(y1)))
            name = f"r{row}c{col}.png"
            tile.save(out_dir / name)
            tiles.append(
                {
                    "file": name,
                    "row": row,
                    "col": col,
                    "box": [
                        x0 / image.width,
                        y0 / image.height,
                        x1 / image.width,
                        y1 / image.height,
                    ],
                    "pixels": [tile.width, tile.height],
                }
            )
    page = {
        "page": 1,
        "grid": [grid, grid],
        "overview": "overview.png",
        "has_text_layer": False,
        "words": [],
        "tiles": tiles,
    }
    return {"source": path.name, "zoom": None, "pages": [page]}


def clear_previous_output(out_dir: Path) -> None:
    """Removes tiles from an earlier run, so a smaller grid doesn't leave stale tiles behind."""
    for p in out_dir.iterdir():
        if p.is_file() and GENERATED_FILES.match(p.name):
            p.unlink()


def find_inputs(paths: list[Path]) -> list[Path]:
    """Expands folders into the PDFs directly inside them; files are used as given."""
    files = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.iterdir() if p.suffix.lower() == ".pdf"))
        else:
            files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        default=[SCRIPT_DIR],
        help="PDFs, images, or folders of PDFs (default: every PDF in this script's folder)",
    )
    parser.add_argument(
        "--zoom", type=float, default=3.0, help="PDF zoom; 3 = 300%% (default: 3)"
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=1600,
        help="maximum longer side of a tile in pixels, overlap included; set to the vision "
        "model's maximum image size (default: 1600)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.15,
        help="share of a tile that overlaps its neighbor, 0.15 = 15%% (default: 0.15)",
    )
    parser.add_argument(
        "--overview-size",
        type=int,
        default=1024,
        help="longer side of each page's overview image in pixels (default: 1024)",
    )
    args = parser.parse_args()

    if not 0 <= args.overlap < 0.5:
        parser.error("--overlap must be at least 0 and below 0.5")
    if args.tile_size < 64 or args.overview_size < 64:
        parser.error("--tile-size and --overview-size must be at least 64 pixels")

    inputs = find_inputs(args.inputs)
    if not inputs:
        where = ", ".join(str(p) for p in args.inputs)
        print(f"No PDFs found in {where}.")
        return

    for path in inputs:
        if not path.is_file():
            print(f"Skipping {path}: not found")
            continue
        suffix = path.suffix.lower()
        if suffix != ".pdf" and suffix not in IMAGE_TYPES:
            print(f"Skipping {path}: not a PDF or image")
            continue

        out_dir = path.parent / f"{path.stem}_tiles"
        out_dir.mkdir(exist_ok=True)
        clear_previous_output(out_dir)

        if suffix == ".pdf":
            manifest = tile_pdf(
                path, out_dir, args.zoom, args.tile_size, args.overlap, args.overview_size
            )
        else:
            manifest = tile_image(
                path, out_dir, args.tile_size, args.overlap, args.overview_size
            )
        manifest["tile_size"] = args.tile_size
        manifest["overlap"] = args.overlap
        (out_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=1), "utf-8")

        count = sum(len(p["tiles"]) for p in manifest["pages"])
        scanned = [p["page"] for p in manifest["pages"] if not p["has_text_layer"]]
        note = f" (no text layer on page(s) {scanned})" if suffix == ".pdf" and scanned else ""
        print(f"{path.name}: {count} tiles in {out_dir}{note}")


if __name__ == "__main__":
    main()
