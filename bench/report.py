"""Generate the benchmark charts and timing tables from saved CUDA results."""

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
INK = "#182634"
DIM = "#435567"
GRID = "#e3e8ec"
HALF_AXIS = 234
ROW_HEIGHT = 84
WORKLOADS = {
    "Chain": ("steps", "Matrix + 2D FFT"),
    "16 FFTs": ("ffts", "16 FFTs"),
    "Request": ("requests", "With transfers"),
}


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
    for work, (section, _) in WORKLOADS.items():
        marker = f'<details id="{section}">'
        before, block = markdown.split(marker)
        current, after = block.split("</details>", 1)
        summary, _ = current.split("</summary>")
        markdown = f"{before}{marker}{summary}</summary>\n\n{table(systems, work)}\n\n</details>{after}"
    return markdown


def comparison(subject, reference):
    change = (median(subject) / median(reference) - 1) * 100
    overlap = min(subject) <= max(reference) and min(reference) <= max(subject)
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
        draw.text((x, y), text, INK, font=font, anchor=anchor)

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
                direct = results[run.case_label(work, size, group, False), "Blood"]
                graph = results[run.case_label(work, size, group, True), "Blood"]
                change, overlap = comparison(graph, direct)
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


def marker(color, radius):
    icon = Image.new("RGBA", (64, 64))
    ImageDraw.Draw(icon).rounded_rectangle((0, 0, 63, 63), radius, color)
    return icon.resize((16, 16), Image.Resampling.LANCZOS)


def draw_client_axes(draw, columns, rows, limit):
    top_edge = min(rows.values())
    bottom_edge = max(rows.values()) + ROW_HEIGHT
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
    small = ImageFont.truetype("DejaVuSans.ttf", 23)
    draw.text((168, 126), "Blood", INK, font=bold, anchor="mm")
    for work, top in rows.items():
        draw.text((40, top + ROW_HEIGHT // 2), WORKLOADS[work][1], INK, anchor="lm")
    for center, title in columns.values():
        draw.text((center, 126), title, INK, font=bold, anchor="mm")
        for dx, text in [(-HALF_AXIS, f"−{limit}%"), (0, "0"), (HALF_AXIS, f"+{limit}%")]:
            draw.text((center + dx, 166), text, DIM, font=small, anchor="mm")
        for step in (-2, -1, 0, 1, 2):
            x = center + step * HALF_AXIS // 2
            draw.line((x, top_edge, x, bottom_edge), DIM if step == 0 else GRID, 2)
        for top in rows.values():
            draw.line((center - 262, top, center + 262, top), GRID, 2)


def client_comparison(systems):
    columns = {"cudarc": (582, "vs. Rust (cudarc)"), "C++": (1138, "vs. CUDA C++")}
    points = {
        (gpu, case, peer): comparison(results[case, "Blood"], results[case, peer])
        for (gpu, results), case, peer in product(systems.items(), CASES, columns)
    }
    limit = max(1, math.ceil(max(abs(change) for change, _ in points.values())))
    overlaps = sum(overlap for _, overlap in points.values())

    image = Image.new("RGBA", (1440, 580), "white")
    draw = ImageDraw.Draw(image)
    draw.font = ImageFont.truetype("DejaVuSans.ttf", 26)
    note = ImageFont.truetype("DejaVuSans.ttf", 24)

    marks = {}
    styles = [(492, 27, "#086d93", 32), (782, 57, "#ac510a", 8)]
    for gpu, (x, offset, color, radius) in zip(systems, styles, strict=True):
        image.alpha_composite(marker(color, radius), (x - 8, 56))
        draw.text((x + 20, 64), f"RTX {gpu}", DIM, anchor="lm")
        marks[gpu] = marker(color + "c7", radius), offset

    rows = {work: 190 + i * ROW_HEIGHT for i, work in enumerate(WORKLOADS)}
    draw_client_axes(draw, columns, rows, limit)
    for (gpu, case, peer), (change, _) in points.items():
        icon, offset = marks[gpu]
        center, _ = columns[peer]
        x = round(center + HALF_AXIS * change / limit)
        image.alpha_composite(icon, (x - 8, rows[case[0]] + offset - 8))

    summary = (
        "Each mark shows the difference in median time for one case. "
        "Negative values mean Blood took less time."
    )
    ranges = f"The ranges over {len(run.ORDERS)} runs overlapped in {overlaps} of {len(points)} comparisons."
    draw.text((40, 484), summary, DIM, font=note, anchor="lm")
    draw.text((40, 520), ranges, DIM, font=note, anchor="lm")
    return image.convert("RGB")


if __name__ == "__main__":
    systems = {gpu: read_results(HERE / "results" / name) for gpu, name in SYSTEMS.items()}
    path = HERE / "README.md"
    updated = guide(path.read_text(encoding="utf-8"), systems)
    heatmap(systems).save(HERE / "graph-replay.png")
    client_comparison(systems).save(HERE / "client-comparison.png")
    path.write_text(updated, encoding="utf-8")
