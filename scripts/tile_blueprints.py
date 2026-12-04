# /// script
# requires-python = ">=3.11"
# dependencies = ["pymupdf", "pillow"]
# ///
"""Splits blueprint PDFs (and images) into overlapping tiles for a vision model.

Each input file gets its own folder next to it, named "<file name>_tiles", with one PNG per tile.
PDF pages are rendered at the given zoom (3 = 300%, like a PDF viewer at 300%). Images are tiled at
their own resolution. Every tile has the same aspect ratio as its page or image.

With no arguments, it tiles every PDF in the current folder. A folder argument tiles every PDF directly
inside it (not in subfolders). Images are only tiled when named directly.

Usage:
    uv run scripts/tile_blueprints.py
    uv run scripts/tile_blueprints.py path/to/folder --zoom 3 --tile-size 1600 --overlap 0.15
    uv run scripts/tile_blueprints.py blueprint.pdf scan.png
"""

import argparse
import math
from pathlib import Path

# pyrefly: ignore [missing-import]
import fitz
from PIL import Image

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# Blueprints are large; without this Pillow refuses big images as a safety measure.
Image.MAX_IMAGE_PIXELS = None


def tile_boxes(width: float, height: float, tile_size: float, overlap: float):
    """Yields (row, column, (x0, y0, x1, y1)) for an n x n grid of equal, overlapping tiles.

    Using the same number of rows and columns keeps every tile at the page's aspect ratio.
    n is chosen so a tile's longer side is about tile_size.
    """
    n = max(1, math.ceil(max(width, height) / tile_size))
    if n == 1:
        yield 1, 1, (0, 0, width, height)
        return

    tile_w = min(width, width / n * (1 + overlap))
    tile_h = min(height, height / n * (1 + overlap))
    step_w = (width - tile_w) / (n - 1)
    step_h = (height - tile_h) / (n - 1)
    for row in range(n):
        for col in range(n):
            x0 = col * step_w
            y0 = row * step_h
            yield row + 1, col + 1, (x0, y0, x0 + tile_w, y0 + tile_h)


def tile_pdf(
    path: Path, out_dir: Path, zoom: float, tile_size: int, overlap: float
) -> int:
    count = 0
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            rect = page.rect
            # tile_size is in output pixels; the page is measured in PDF points
            for row, col, (x0, y0, x1, y1) in tile_boxes(
                rect.width, rect.height, tile_size / zoom, overlap
            ):
                clip = fitz.Rect(rect.x0 + x0, rect.y0 + y0, rect.x0 + x1, rect.y0 + y1)
                pixmap = page.get_pixmap(matrix=matrix, clip=clip)
                pixmap.save(out_dir / f"page{page_num}_r{row}c{col}.png")
                count += 1
    return count


def tile_image(path: Path, out_dir: Path, tile_size: int, overlap: float) -> int:
    count = 0
    with Image.open(path) as image:
        for row, col, (x0, y0, x1, y1) in tile_boxes(
            image.width, image.height, tile_size, overlap
        ):
            tile = image.crop((round(x0), round(y0), round(x1), round(y1)))
            # PNG can't store CMYK, which some scanned or printed images use
            if tile.mode == "CMYK":
                tile = tile.convert("RGB")
            tile.save(out_dir / f"r{row}c{col}.png")
            count += 1
    return count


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
        default=[Path(".")],
        help="PDFs, images, or folders of PDFs (default: every PDF in the current folder)",
    )
    parser.add_argument(
        "--zoom", type=float, default=3.0, help="PDF zoom; 3 = 300%% (default: 3)"
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=1600,
        help="longer side of a tile in pixels, before overlap (default: 1600)",
    )
    parser.add_argument(
        "--overlap",
        type=float,
        default=0.15,
        help="how much neighboring tiles overlap, 0.15 = 15%% (default: 0.15)",
    )
    args = parser.parse_args()

    inputs = find_inputs(args.inputs)
    if not inputs:
        print("No PDFs found.")
        return

    for path in inputs:
        if not path.is_file():
            print(f"Skipping {path}: not found")
            continue

        out_dir = path.parent / f"{path.stem}_tiles"
        out_dir.mkdir(exist_ok=True)

        if path.suffix.lower() == ".pdf":
            count = tile_pdf(path, out_dir, args.zoom, args.tile_size, args.overlap)
        elif path.suffix.lower() in IMAGE_TYPES:
            count = tile_image(path, out_dir, args.tile_size, args.overlap)
        else:
            print(f"Skipping {path}: not a PDF or image")
            continue

        print(f"{path.name}: {count} tiles in {out_dir}")


if __name__ == "__main__":
    main()
