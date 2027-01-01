"""Generate the heatmap and timing tables from saved CUDA benchmark results."""

import csv
import math
from itertools import product
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

import run

HERE = Path(__file__).resolve().parent
CASES = tuple(dict.fromkeys(t.label() for t in run.schedule() if t.measured()))
SYSTEMS = {"3080 Laptop": "rtx-3080-laptop.csv", "5070 Ti": "rtx-5070-ti.csv"}
OVERLAP = "#e5e9ef"


def process_times(row, key, location):
    case, client = key
    if row[:4] != [*case, client] or len(row) != len(run.CSV_HEADER):
        raise ValueError(f"Expected {case} for {client} at {location}")
    times = list(map(float, row[4:]))
    if not all(math.isfinite(t) and t > 0 for t in times):
        raise ValueError(f"Invalid time at {location}")
    return times


def read_results(path):
    with path.open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        if next(rows, None) != run.CSV_HEADER:
            raise ValueError(f"Unexpected columns in {path}")
        expected = product(CASES, run.CLIENTS)
        return {
            key: process_times(row, key, f"{path}:{rows.line_num}")
            for key, row in zip(expected, rows, strict=True)
        }


def table(systems, work):
    shape = "Streams and FFTs per call" if work == "16 FFTs" else "Matrix size"
    rows = [["RTX GPU", shape, "Mode", "Blood", "Rust (cudarc)", "CUDA C++"]]
    cases = (case for case in CASES if case[0] == work)
    for (gpu, results), case in product(systems.items(), cases):
        times = [run.summary(results[case, client]) for client in run.CLIENTS]
        rows.append([gpu, *case[1:], *times])
    widths = [max(map(len, col)) for col in zip(*rows, strict=True)]
    rows.insert(1, ["-" * w if i < 3 else "-" * (w - 1) + ":" for i, w in enumerate(widths)])
    return "\n".join(format_row(row, widths) for row in rows)


def format_row(row, widths):
    cells = [v.ljust(w) if i < 3 else v.rjust(w) for i, (v, w) in enumerate(zip(row, widths))]
    return "| " + " | ".join(cells) + " |"


def guide(markdown, systems):
    for section, work in [("steps", "Chain"), ("ffts", "16 FFTs"), ("requests", "Request")]:
        marker = f'<details id="{section}">'
        before, block = markdown.split(marker)
        current, after = block.split("</details>", 1)
        summary, _ = current.split("</summary>")
        markdown = f"{before}{marker}{summary}</summary>\n\n{table(systems, work)}\n\n</details>{after}"
    return markdown


def comparison(results, work, size, group):
    direct = results[run.case_label(work, size, group, False), "Blood"]
    graph = results[run.case_label(work, size, group, True), "Blood"]
    change = (median(graph) / median(direct) - 1) * 100
    overlap = min(graph) <= max(direct) and min(direct) <= max(graph)
    return change, overlap


def cell_color(change):
    rgb = (28, 164, 149) if change < 0 else (247, 143, 27)
    weight = min(0.8, 0.1 + 0.015 * abs(change))
    return tuple(round(255 - (255 - c) * weight) for c in rgb)


def heatmap(systems):
    image = Image.new("RGB", (1600, 844), "white")
    draw = ImageDraw.Draw(image)
    normal = ImageFont.truetype("DejaVuSans.ttf", 26)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
    title = ImageFont.truetype("DejaVuSans-Bold.ttf", 36)

    def label(x, y, text, font=normal, anchor="ls"):
        draw.text((x, y), text, "#182634", font=font, anchor=anchor)

    label(40, 64, "CUDA graph replay in Blood", title)
    label(40, 110, f"Change in median time compared with direct calls  ·  {len(run.ORDERS)} runs per case")
    for x, text, color in [(820, "Less time", cell_color(-40)), (1040, "More time", cell_color(40))]:
        draw.rounded_rectangle((x, 41, x + 24, 65), 4, color)
        label(x + 36, 62, text)
    label(1284, 62, "* Ranges overlap")

    column_lefts = (472, 740, 1032, 1300)
    for left, gpu in zip(column_lefts[::2], systems, strict=True):
        label(left + 264, 172, f"RTX {gpu}", bold, "ms")
        draw.line((left, 192, left + 526, 192), "#a6b3be", 2)

    def section(y, heading, columns, rows):
        label(40, y, heading, bold)
        for j, (name, _, _) in enumerate(rows):
            label(40, y + 70 + j * 80, name)
        data = product(systems.values(), columns)
        for x, (results, (size, column)) in zip(column_lefts, data, strict=True):
            label(x + 130, y, column, normal, "ms")
            for j, (_, work, group) in enumerate(rows):
                top = y + 24 + j * 80
                change, overlap = comparison(results, work, size, group)
                fill = OVERLAP if overlap else cell_color(change)
                draw.rounded_rectangle((x, top, x + 257, top + 69), 8, fill)
                value = f"{change:+.1f}%".replace("-", "−")
                label(x + 130, top + 46, value + ("*" if overlap else ""), bold, "ms")

    section(236, "Matrix product + 2D FFT", [(64, "64 × 64"), (256, "256 × 256")], [
        ("1 step per replay", "chain", 1),
        ("8 steps per replay", "chain", 8),
        ("32 steps per replay", "chain", 32),
        ("1 step + transfers", "request", 1),
    ])
    section(632, "16 × 1,024-point FFTs", [(1, "1 stream"), (2, "2 streams")], [
        ("1 FFT per call", "fft", 1),
        ("8 FFTs per call", "fft", 8),
    ])
    return image


if __name__ == "__main__":
    systems = {gpu: read_results(HERE / "results" / name) for gpu, name in SYSTEMS.items()}
    path = HERE / "README.md"
    updated = guide(path.read_text(encoding="utf-8"), systems)
    heatmap(systems).save(HERE / "graph-replay.png")
    path.write_text(updated, encoding="utf-8")
