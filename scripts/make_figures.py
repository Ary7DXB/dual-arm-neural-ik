"""Experiment figures - draw SVG charts from the result CSVs (standard library only).

Not needed to run the system; it only visualises results that the other scripts produced.
Run it again after re-running any experiment so the figures match the CSVs.

Outputs (results/figures/):
  pipeline.svg          method overview (FK -> datasets -> network -> evaluation)
  network.svg           shared network layout (from train_nn.MODEL_CONFIGS)
  training_curves.svg   train / validation MSE per epoch, small / medium / large
  position_errors.svg   Analytical FK vs Webots position error, mean +/- 1 SD
  scara_webots_z.svg    SCARA simulation: target z vs Webots-measured z (large model)
"""

import csv
import math
from pathlib import Path
from xml.sax.saxutils import escape

from train_nn import MODEL_CONFIGS

PROJECT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODEL_SIZES = ("small", "medium", "large")

FONT = "Arial, Helvetica, sans-serif"
INK, MUTED, GRID, FRAME = "#0f172a", "#475569", "#e2e8f0", "#64748b"
SIZE_COLOURS = {"small": "#dc2626", "medium": "#2563eb", "large": "#16a34a"}
# Same hue per arm; lighter shade = Webots evaluation.
SERIES_COLOURS = {("scara", "fk"): "#0284c7", ("scara", "webots"): "#7dd3fc",
                  ("ned", "fk"): "#ea580c", ("ned", "webots"): "#fdba74"}


# --------------------------------------------------------------------------- helpers

def read_csv(name):
    with (RESULTS_DIR / name).open("r", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def text(x, y, content, size=13, anchor="middle", weight="normal", fill=INK, extra=""):
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" {extra}>{escape(str(content))}</text>')


def svg_document(width, height, body):
    return (f'<svg viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="{FONT}">\n'
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>\n' + "\n".join(body) + "\n</svg>\n")


def nice_ceiling(value):
    """Round up to 1, 2 or 5 times a power of ten (for axis limits)."""
    exponent = 10 ** math.floor(math.log10(value))
    for step in (1, 2, 5, 10):
        if value <= step * exponent:
            return step * exponent
    return 10 * exponent


def mean_error_mm(rows):
    return sum(float(row["error_m"]) for row in rows) / len(rows) * 1000


# --------------------------------------------------------------------------- figures

def pipeline_figure():
    """Five boxes describing the method, with the measured FK precision from the simulator baseline check."""
    scara_fk = mean_error_mm(read_csv("fk_check_scara_fk_precision.csv"))
    ned_fk = mean_error_mm(read_csv("fk_check_ned_fk_precision.csv"))
    layers = " - ".join(str(n) for n in MODEL_CONFIGS["large"]["hidden_layers"])
    boxes = [
        ("1. Forward kinematics", "#1d4ed8", ["SCARA (q1, q2, q4) -> (x, y, z)", "Ned (q1, q2, q3) -> (x, y, z)",
                                              "Checked against Webots TCP:", f"SCARA {scara_fk:.2f} mm, Ned {ned_fk:.2f} mm"]),
        ("2. Datasets", "#15803d", ["Elbow-up: elbow joint > 0", "Joints normalised to [-1, 1]",
                                    "Nested 1k / 5k / 20k per arm", "80/20 train/val + 1k test"]),
        ("3. Shared network", "#b45309", ["In: [is_scara, is_ned, x, y, z]", f"Hidden: {layers} (ReLU)",
                                          "Out: q1n, q2n, q3n in [-1, 1]", "Adam, MSE, 3 model sizes"]),
        ("4. De-normalise", "#7e22ce", ["q = qmin + (qn + 1)/2 · Δq", "SCARA: rad, rad, m",
                                        "Ned: rad, rad, rad", "-> motor commands"]),
        ("5. Evaluation", "#be123c", ["Analytical FK", "1,000 test targets / arm",
                                      "Webots simulation", "first 100 test targets / arm"]),
    ]
    box_w, gap, margin, height = 212, 30, 8, 190
    width = 2 * margin + len(boxes) * box_w + (len(boxes) - 1) * gap
    body = ['<defs><marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#1e3a8a"/></marker></defs>']
    for i, (title, colour, lines) in enumerate(boxes):
        x = margin + i * (box_w + gap)
        body.append(f'<rect x="{x}" y="10" width="{box_w}" height="{height - 20}" rx="10" fill="#ffffff" '
                    f'stroke="{colour}" stroke-width="2.5"/>')
        body.append(text(x + box_w / 2, 40, title, size=17, weight="bold", fill=colour))
        for j, line in enumerate(lines):
            body.append(text(x + box_w / 2, 72 + j * 26, line, size=13.5))
        if i < len(boxes) - 1:
            body.append(f'<line x1="{x + box_w + 2}" y1="{height / 2}" x2="{x + box_w + gap - 4}" '
                        f'y2="{height / 2}" stroke="#1e3a8a" stroke-width="3" marker-end="url(#arrow)"/>')
    return svg_document(width, height, body)


def network_figure(max_drawn=5):
    """Layer diagram of the shared network; at most `max_drawn` neurons are drawn per layer."""
    hidden = MODEL_CONFIGS["large"]["hidden_layers"]
    layers = [("Input (5)", ["is_scara", "is_ned", "x (m)", "y (m)", "z (m)"], "#1d4ed8")]
    layers += [(f"Hidden {i + 1} ({n} ReLU)", [None] * min(n, max_drawn), "#0f766e") for i, n in enumerate(hidden)]
    layers.append(("Output (3, linear)", ["q1n", "q2n", "q3n"], "#b45309"))

    width, height, top, spacing = 860, 290, 60, 36
    xs = [110 + i * (width - 230) / (len(layers) - 1) for i in range(len(layers))]
    centres = [[top + 2 * spacing - (len(nodes) - 1) * spacing / 2 + k * spacing for k in range(len(nodes))]
               for _, nodes, _ in layers]
    body = []
    for i in range(len(layers) - 1):  # connections
        for y1 in centres[i]:
            for y2 in centres[i + 1]:
                body.append(f'<line x1="{xs[i]:.1f}" y1="{y1:.1f}" x2="{xs[i + 1]:.1f}" y2="{y2:.1f}" '
                            f'stroke="#cbd5e1" stroke-width="0.8"/>')
    for i, (title, nodes, colour) in enumerate(layers):
        body.append(text(xs[i], 28, title, size=14, weight="bold", fill=colour))
        for y, label in zip(centres[i], nodes):
            body.append(f'<circle cx="{xs[i]:.1f}" cy="{y:.1f}" r="13" fill="#ffffff" stroke="{colour}" stroke-width="2"/>')
            if label and i == 0:
                body.append(text(xs[i] - 22, y + 5, label, anchor="end"))
            elif label:
                body.append(text(xs[i] + 22, y + 5, label, anchor="start"))
        if 0 < i < len(layers) - 1 and hidden[i - 1] > max_drawn:
            body.append(text(xs[i], centres[i][-1] + 32, "...", size=16, fill=MUTED))
    body.append(text(width / 2, height - 10, "Output clipped to [-1, 1], then de-normalised per robot", size=13, fill=MUTED))
    return svg_document(width, height, body)


def training_curves_figure():
    """Train (dashed) and validation (solid) MSE per epoch on a log scale."""
    histories = {size: read_csv(f"training_history_{size}.csv") for size in MODEL_SIZES}
    summary = {row["model_size"]: row for row in read_csv("training_summary.csv")}
    values = [float(r[k]) for rows in histories.values() for r in rows for k in ("train_mse", "val_mse")]
    log_lo, log_hi = math.floor(math.log10(min(values)) * 2) / 2, math.ceil(math.log10(max(values)) * 2) / 2
    max_epoch = max(int(rows[-1]["epoch"]) for rows in histories.values())

    width, height, left, right, top, bottom = 700, 300, 80, 20, 40, 50
    plot_w, plot_h = width - left - right, height - top - bottom

    def px(epoch):
        return left + epoch / max_epoch * plot_w

    def py(mse):
        return top + (1 - (math.log10(mse) - log_lo) / (log_hi - log_lo)) * plot_h

    body = [text(width / 2, 22, "Training (dashed) and validation (solid) MSE per epoch", size=15, weight="bold")]
    exponent = log_lo
    while exponent <= log_hi + 1e-9:
        y = py(10 ** exponent)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, y + 4, f"{10 ** exponent:.0e}".replace("e-0", "e-"), size=12, anchor="end", fill=MUTED))
        exponent += 0.5
    for epoch in range(0, max_epoch + 1, 50):
        body.append(text(px(epoch), height - bottom + 18, epoch, size=12, fill=MUTED))
    for size, rows in histories.items():
        for key, dash, stroke in (("train_mse", 'stroke-dasharray="5,4"', 1.6), ("val_mse", "", 2.4)):
            points = " ".join(f"{px(int(r['epoch'])):.1f},{py(float(r[key])):.1f}" for r in rows)
            body.append(f'<polyline fill="none" stroke="{SIZE_COLOURS[size]}" stroke-width="{stroke}" {dash} points="{points}"/>')
    body.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{FRAME}"/>')
    body.append(text(left + plot_w / 2, height - 10, "Epoch", weight="bold"))
    body.append(text(20, top + plot_h / 2, "MSE (normalised joints)", weight="bold",
                     extra=f'transform="rotate(-90 20 {top + plot_h / 2})"'))
    for i, size in enumerate(MODEL_SIZES):  # legend
        y = top + 18 + i * 20
        body.append(f'<line x1="{width - right - 190}" y1="{y}" x2="{width - right - 165}" y2="{y}" '
                    f'stroke="{SIZE_COLOURS[size]}" stroke-width="3"/>')
        body.append(text(width - right - 158, y + 4, f"{size.capitalize()} ({int(summary[size]['combined_train_samples']):,} train)",
                         size=12, anchor="start"))
    return svg_document(width, height, body)


def position_errors_figure():
    """Grouped bars: mean position error +/- 1 SD for every model, arm and evaluation."""
    stats = {}
    for task, name in (("fk", "analytical_ik_position_errors.csv"), ("webots", "webots_ik_position_errors.csv")):
        for row in read_csv(name):
            stats[(row["model_size"], row["robot"], task)] = (float(row["pos_error_mean_m"]) * 1000,
                                                             float(row["pos_error_std_m"]) * 1000)
    y_max = nice_ceiling(max(mean + std for mean, std in stats.values()))
    series = [("scara", "fk", "SCARA FK (n=1000)"), ("scara", "webots", "SCARA Webots (n=100)"),
              ("ned", "fk", "Ned FK (n=1000)"), ("ned", "webots", "Ned Webots (n=100)")]

    width, height, left, right, top, bottom = 720, 320, 60, 20, 40, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    group_w, bar_w = plot_w / len(MODEL_SIZES), 36

    def py(mm):
        return top + (1 - min(mm, y_max) / y_max) * plot_h

    body = [text(width / 2, 22, "Analytical FK vs Webots: TCP position error, mean +/- 1 SD (mm)", size=15, weight="bold")]
    for k in range(6):
        tick = y_max * k / 5
        body.append(f'<line x1="{left}" y1="{py(tick):.1f}" x2="{width - right}" y2="{py(tick):.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, py(tick) + 4, f"{tick:g}", size=12, anchor="end", fill=MUTED))
    for g, size in enumerate(MODEL_SIZES):
        x0 = left + g * group_w + (group_w - len(series) * (bar_w + 6)) / 2
        for s, (robot, task, _) in enumerate(series):
            mean, std = stats[(size, robot, task)]
            x = x0 + s * (bar_w + 6)
            body.append(f'<rect x="{x:.1f}" y="{py(mean):.1f}" width="{bar_w}" height="{top + plot_h - py(mean):.1f}" '
                        f'fill="{SERIES_COLOURS[(robot, task)]}"/>')
            cx = x + bar_w / 2
            body.append(f'<line x1="{cx:.1f}" y1="{py(mean + std):.1f}" x2="{cx:.1f}" y2="{py(max(0, mean - std)):.1f}" '
                        f'stroke="{INK}" stroke-width="1.5"/>')
            body.append(f'<line x1="{cx - 5:.1f}" y1="{py(mean + std):.1f}" x2="{cx + 5:.1f}" y2="{py(mean + std):.1f}" '
                        f'stroke="{INK}" stroke-width="1.5"/>')
            body.append(text(cx, py(mean + std) - 6, f"{mean:.2f}", size=11, weight="bold"))
        body.append(text(left + (g + 0.5) * group_w, top + plot_h + 20, f"{size.capitalize()} model", weight="bold"))
    body.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{FRAME}"/>')
    body.append(text(18, top + plot_h / 2, "Position error (mm)", weight="bold",
                     extra=f'transform="rotate(-90 18 {top + plot_h / 2})"'))
    for s, (robot, task, label) in enumerate(series):  # legend, 2 x 2
        x, y = left + 10 + (s % 2) * 300, height - 34 + (s // 2) * 20
        body.append(f'<rect x="{x}" y="{y - 11}" width="13" height="13" fill="{SERIES_COLOURS[(robot, task)]}"/>')
        body.append(text(x + 20, y, label, size=12, anchor="start"))
    return svg_document(width, height, body)


def scara_webots_z_figure(model_size="large"):
    """SCARA simulation: target z from the test set vs z measured in Webots (one point per target)."""
    rows = [r for r in read_csv("webots_ik_scara_samples.csv") if r["model_size"] == model_size]
    true_z = [float(r["true_z_m"]) for r in rows]
    webots_z = [float(r["webots_z_m"]) for r in rows]
    lowest = min(webots_z)
    lo, hi = min(true_z + webots_z) - 0.01, max(true_z + webots_z) + 0.01

    width, height, left, right, top, bottom = 640, 320, 70, 20, 40, 50
    plot_w, plot_h = width - left - right, height - top - bottom

    def px(z):
        return left + (z - lo) / (hi - lo) * plot_w

    def py(z):
        return top + (1 - (z - lo) / (hi - lo)) * plot_h

    body = [text(width / 2, 22, f"SCARA simulation ({model_size} model): target z vs Webots-measured z",
                 size=15, weight="bold")]
    tick = math.ceil(lo / 0.04) * 0.04
    while tick <= hi:
        body.append(f'<line x1="{left}" y1="{py(tick):.1f}" x2="{width - right}" y2="{py(tick):.1f}" stroke="{GRID}"/>')
        body.append(text(left - 8, py(tick) + 4, f"{tick:.2f}", size=12, anchor="end", fill=MUTED))
        body.append(text(px(tick), top + plot_h + 18, f"{tick:.2f}", size=12, fill=MUTED))
        tick += 0.04
    body.append(f'<line x1="{px(lo):.1f}" y1="{py(lo):.1f}" x2="{px(hi):.1f}" y2="{py(hi):.1f}" '
                f'stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="5,4"/>')
    body.append(f'<line x1="{left}" y1="{py(lowest):.1f}" x2="{width - right}" y2="{py(lowest):.1f}" '
                f'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="3,3"/>')
    body.append(text(width - right - 6, py(lowest) - 6, f"lowest measured z = {lowest:.4f} m",
                     size=12, anchor="end", weight="bold", fill="#dc2626"))
    for tz, wz in zip(true_z, webots_z):
        colour = "#dc2626" if tz < lowest else "#0284c7"
        body.append(f'<circle cx="{px(tz):.1f}" cy="{py(wz):.1f}" r="4" fill="{colour}" fill-opacity="0.8"/>')
    body.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="{FRAME}"/>')
    body.append(text(left + plot_w / 2, height - 10, "Target z from test set (m)", weight="bold"))
    body.append(text(18, top + plot_h / 2, "Measured z in Webots (m)", weight="bold",
                     extra=f'transform="rotate(-90 18 {top + plot_h / 2})"'))
    body.append(text(left + 10, top + 18, "dashed grey: measured = target", size=12, anchor="start", fill=MUTED))
    return svg_document(width, height, body)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = {
        "pipeline.svg": pipeline_figure,
        "network.svg": network_figure,
        "training_curves.svg": training_curves_figure,
        "position_errors.svg": position_errors_figure,
        "scara_webots_z.svg": scara_webots_z_figure,
    }
    for name, build in figures.items():
        (FIGURES_DIR / name).write_text(build(), encoding="utf-8")
        print(f"Saved {FIGURES_DIR / name}")


if __name__ == "__main__":
    main()
