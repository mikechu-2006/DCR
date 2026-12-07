"""Build the print PDF and editable SVG for the 800 × 1000 mm poster."""
from base64 import b64encode
from csv import DictReader
from html import escape
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import cairo
import gi

gi.require_version("Rsvg", "2.0")
from gi.repository import Rsvg

ASSETS = Path(__file__).resolve().parent
ROOT = ASSETS.parents[1]
P4_METRICS = ROOT / "results/unified/full_p4_s1/metrics_ext.csv"
PAPER = "#f7f9fa"
INK = "#172833"
MUTED = "#465562"
RULE = "#b8c9d1"
TEAL = "#006d64"
AMBER = "#9a430a"
PURPLE = "#484599"
SLATE = "#465d70"
SIGNAL_BLUE = "#1257cf"
WHITE = "#ffffff"
SVG_NS = "http://www.w3.org/2000/svg"
MODEL_BOX = (140, 405, 520, 270)
SIDE_CHARTS = (
    ("regret_o2jam_3s", 10, 135, 120, 540),
    ("we_want_to_run_o2jam_3s", 670, 135, 120, 540),
)
PAGE_IMAGES = (
    ("cover_a.png", 10, 65, 120, 44),
    ("cover_b.png", 670, 65, 120, 44),
    ("product_card_a.png", 400, 750, 192, 202),
    ("product_card.png", 598, 750, 192, 202),
)


def svg_document(content):
    return (
        f'<svg xmlns="{SVG_NS}" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        'width="800mm" height="1000mm" viewBox="0 0 800 1000">'
        '<title>Which Chart Is Harder?</title>'
        '<defs><marker id="arrow" markerUnits="userSpaceOnUse" markerWidth="5" markerHeight="6" '
        'refX="4.3" refY="3" orient="auto"><path d="M1 0.8 L4.3 3 L1 5.2" '
        'fill="none" stroke="#263b4a" stroke-width="0.8"/></marker></defs>\n'
        + content + "\n</svg>\n"
    )


class Artwork:
    def __init__(self):
        self.elements = []

    def label(self, x, y, value, size, *, weight=400, fill=INK, anchor="start", spacing=0, family="Nimbus Sans, sans-serif"):
        self.elements.append(
            f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" '
            f'letter-spacing="{spacing}">{escape(value)}</text>'
        )

    def box(self, x, y, width, height, fill, *, radius=0, stroke="none", stroke_width=0):
        self.elements.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" rx="{radius}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"/>'
        )

    def path(self, data, stroke, *, width=0.6, dash="", arrow=False):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        arrow_attr = ' marker-end="url(#arrow)"' if arrow else ""
        self.elements.append(
            f'<path d="{data}" stroke="{stroke}" stroke-width="{width}" fill="none" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash_attr}{arrow_attr}/>'
        )

    def dot(self, x, y, radius, fill):
        self.elements.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{fill}"/>')

    def render(self, ctx):
        svg = svg_document("".join(self.elements))
        render_svg(ctx, Rsvg.Handle.new_from_data(svg.encode()), 0, 0, 800, 1000)


def render_svg(ctx, source, x, y, width, height):
    viewport = Rsvg.Rectangle()
    viewport.x, viewport.y = x, y
    viewport.width, viewport.height = width, height
    if not source.render_document(ctx, viewport):
        raise RuntimeError("SVG rendering failed")


def header(art):
    art.box(0, 0, 800, 1000, PAPER)
    art.box(0, 0, 800, 135, INK)
    art.label(14, 18, "AIAA 3111 COURSE PROJECT POSTER", 7.2, weight=700, spacing=0.8, fill=WHITE)
    art.label(786, 18, "Group 42   /   CHU Wenhao & WANG Xiangqian", 7.2, fill=WHITE, anchor="end")
    art.path("M14 25 H786", "#75868c", width=0.5)
    art.label(400, 78, "Which Chart Is Harder?", 48, anchor="middle", spacing=-1.3,
              fill=WHITE, family="Nimbus Roman, serif")
    art.label(400, 99, "Learning osu!mania chart difficulty from player performance", 11.7,
              fill=WHITE, anchor="middle")
    for x, letter, name, label, color in (
        (10, "A", "Triumph & Regret", "Regret  ·  314–317 s", SLATE),
        (670, "B", "We Want To Run", "elekton’s sprint  ·  53–56 s", SIGNAL_BLUE),
    ):
        art.box(x, 111, 120, 22, color, radius=2)
        art.label(x + 8, 128, letter, 13, weight=700, fill=WHITE)
        art.label(x + 23, 121, name, 8.5, weight=700, fill=WHITE)
        art.label(x + 23, 130, label, 6.6, fill=WHITE)
    # Stars come from the Full metadata. Density counts each hit object once
    # across the full chart, from the first onset through the last object end.
    for x, anchor, star, density in (
        (141, "start", 5.48188, 3853 / 318.171),
        (659, "end", 5.38855, 2874 / 241.873),
    ):
        art.label(x, 121, f"official difficulty: {star:.2f} ★", 8.5, weight=700, fill=WHITE, anchor=anchor)
        art.label(x, 130, f"Global density  {density:.2f} notes/s", 7.4, fill="#d3dfdf", anchor=anchor)
    art.label(400, 129, "Press the matching key when a note reaches the line.", 7.4,
              fill="#d3dfdf", anchor="middle")


def player_comparison(art, case):
    total = sum(case.values())
    art.label(153, 154, "SAME-PLAYER COMPARISON", 7.5, weight=700, spacing=0.7, fill=MUTED)
    art.label(153, 178, "Which chart will the same", 16.5, weight=700)
    art.label(153, 197, "player play more accurately?", 16.5, weight=700)
    art.label(153, 214, "We compare each player’s best recorded accuracy (ACC)", 8.5, fill=MUTED)
    art.label(153, 226, "on two charts they played repeatedly.", 8.5, fill=MUTED)
    art.label(646, 187, f"{case['higher_a'] / total:.1%}", 42, anchor="end", fill=SIGNAL_BLUE,
              family="Nimbus Roman, serif")
    art.label(646, 203, "had lower ACC on B", 10.5, weight=700, anchor="end", fill=SIGNAL_BLUE)
    art.label(646, 218, f"Across {total:,} shared player segments", 8, fill=MUTED, anchor="end")
    bar_left, bar_width = 153, 494
    for label, count, color in (
        ("Lower on A", case["higher_b"], SLATE),
        ("Tie", case["ties"], "#687782"),
        ("Lower on B", case["higher_a"], SIGNAL_BLUE),
    ):
        share = count / total
        width = share * bar_width
        if count:
            art.box(bar_left, 238, width, 12, color)
            art.label(bar_left + width / 2, 246.9, f"{label} · {share:.1%}", 7.5,
                      weight=700, fill=WHITE, anchor="middle")
        bar_left += width
    art.label(153, 265, f"{case['higher_b']} lower on A", 8.6, weight=700, fill=SLATE)
    art.label(400, 265, f"{case['ties']} ties", 8, fill=MUTED, anchor="middle")
    art.label(647, 265, f"{case['higher_a']} lower on B", 8.6, weight=700, fill=SIGNAL_BLUE, anchor="end")
    art.label(153, 278, "Best accuracy on the full charts. The side panels show excerpts.", 8.1, fill=MUTED)
    art.path("M153 285 H647", RULE)


def likelihood(art):
    art.label(153, 304, "How does one comparison train the model?", 13.5, weight=700)
    art.label(153, 323, "One observed comparison", 7.9, weight=700, fill=PURPLE, spacing=0.3)
    art.label(153, 336.5, "A player’s best accuracy is higher", 10.2, weight=700)
    art.label(153, 347.8, "on chart A than on chart B.", 10.2, weight=700)
    art.elements.append(
        f'<text x="153" y="363" font-family="Nimbus Sans, sans-serif" font-size="10.7" '
        f'font-weight="700" fill="{INK}">P(ACC'
        '<tspan baseline-shift="sub" font-size="7">A</tspan> &gt; ACC'
        '<tspan baseline-shift="sub" font-size="7">B</tspan>) = σ(d'
        '<tspan baseline-shift="sub" font-size="7">B</tspan> − d'
        '<tspan baseline-shift="sub" font-size="7">A</tspan>)</text>'
    )
    art.label(153, 375, "d is the model’s difficulty score.", 7.7, fill=MUTED)
    art.label(425, 323, "Illustrative probabilities for this outcome", 7.7, weight=700, fill=PURPLE)
    for x, probability, loss in ((425, "20%", "1.61"), (501, "50%", "0.693"), (577, "80%", "0.22")):
        card_fill = {"20%": "#eef0fa", "50%": "#dce1f6", "80%": PURPLE}[probability]
        card_ink = WHITE if probability == "80%" else PURPLE
        art.box(x, 328, 70, 39, card_fill, radius=3.2)
        art.label(x + 35, 341.5, probability, 11.5, weight=700, fill=card_ink, anchor="middle")
        art.label(x + 35, 353.5, f"−ln P = {loss}", 9.5, weight=700, fill=card_ink, anchor="middle")
        if probability == "50%":
            art.label(x + 35, 363, "Random guess", 7.1, fill=PURPLE, anchor="middle")
    art.label(153, 387, "Each linear head minimizes mean negative log-likelihood (NLL) over all training comparisons, "
              "with L2 regularization.", 8.2, weight=700, fill=PURPLE)


def results(art, metrics):
    estimators = (
        ("rules", "Sunny + MinaCalc", MUTED),
        ("D_ext5", "DCR", TEAL),
        ("cm3p_ext", "CM3P", AMBER),
        ("star", "osu! official star rating", "#626a86"),
    )
    art.box(10, 683, 375, 283, "#eef4f7")
    art.path("M10 680 H790", RULE, width=1)
    art.label(17, 704, "Predicting player performance", 16.2, weight=700)
    coverage = metrics["rules"]
    art.label(17, 718, f"Full pair-best · {coverage['test_pairs']:,} test comparisons · "
              f"{coverage['test_charts']:,} test charts", 8.0, fill=MUTED)
    art.label(
        17, 729, "Test NLL · All comparisons between different charts played by the same test player",
        8.0, fill=MUTED,
    )
    art.box(17, 736, 361, 15, "#294965")
    art.label(24, 746.6, "Estimator", 8.6, fill=WHITE, weight=700)
    art.label(275, 746.6, "NLL ↓", 8.6, fill=WHITE, weight=700, anchor="end")
    art.label(371, 746.6, "Weighted Spearman ↑", 8.6, fill=WHITE, weight=700, anchor="end")
    best_nll = min(metrics[key]["pair_nll"] for key, _, _ in estimators)
    best_rho = max(metrics[key]["spearman_chart_weighted"] for key, _, _ in estimators)
    for index, (key, name, color) in enumerate(estimators):
        y = 763 + index * 14
        data = metrics[key]
        if key in ("D_ext5", "cm3p_ext"):
            art.box(17, y - 9.6, 361, 13.8, "#d8f3eb" if key == "D_ext5" else "#fff0df")
        art.dot(27, y - 2.7, 2.0, color)
        art.label(34, y, name, 8.9, weight=700 if key in ("D_ext5", "cm3p_ext") else 400, fill=color)
        art.label(275, y, f"{data['pair_nll']:.3f}", 9.5,
                  weight=700 if data["pair_nll"] == best_nll else 400, fill=color, anchor="end")
        art.label(371, y, f"{data['spearman_chart_weighted']:.3f}", 9.5,
                  weight=700 if data["spearman_chart_weighted"] == best_rho else 400, fill=color, anchor="end")
        art.path(f"M17 {y + 4.2} H378", RULE, width=0.35)
    art.label(17, 819, "50/50 reference NLL = 0.693 · Ties count half toward each outcome.", 7.1, fill=MUTED)

    art.label(17, 840, "DCR leads on NLL", 13.2, fill=TEAL, weight=700)
    art.label(245, 839.5, "Better performance", 8, weight=700, fill=MUTED, anchor="middle")
    art.path("M112 844.9 H376", MUTED, width=0.65, arrow=True)
    plot_rows = (868, 884, 900, 916)
    for y, (_, name, color) in zip(plot_rows, estimators):
        art.label(17, y + 2.7, name, 7.7, weight=700, fill=color)
    for field, title, left, right, first, last, ticks in (
        ("pair_nll", "NLL · lower is better", 112, 236, 0.65, 0.54, (0.65, 0.60, 0.55)),
        ("spearman_chart_weighted", "Weighted Spearman · higher is better",
         254, 378, 0.39, 0.62, (0.40, 0.45, 0.50, 0.55, 0.60)),
    ):
        def point(value):
            return left + (value - first) / (last - first) * (right - left)

        art.label((left + right) / 2, 853.5, title, 7.5, weight=700, anchor="middle")
        for tick in ticks:
            x = point(tick)
            art.path(f"M{x} 859 V928", RULE, width=0.45, dash="2 2")
            art.label(x, 939, f"{tick:.2f}", 7.3, fill=MUTED, anchor="middle")
        for y, (key, _, color) in zip(plot_rows, estimators):
            x = point(metrics[key][field])
            assert left <= x <= right
            art.path(f"M{left} {y} H{right}", "#dce0dd", width=0.5)
            art.dot(x, y, 3.4, color)
        art.path(f"M{left} 928 H{right}", MUTED, width=0.55)
    art.label(17, 954, f"Spearman weighted by chart count across {metrics['rules']['spearman_n_segments']:,} "
              "test player segments (≥10 charts each).", 7.1, fill=MUTED)

    art.label(400, 704, "In-game difficulty estimates", 14.5, weight=700)
    art.label(400, 720, "DCR · 1× speed", 8.1, fill=MUTED)
    for x, letter, name, color in (
        (400, "A", "Triumph & Regret", SLATE),
        (598, "B", "We Want To Run", SIGNAL_BLUE),
    ):
        art.box(x, 735, 192, 13, color, radius=2)
        art.label(x + 6, 744.3, f"{letter}   {name}", 7.9, weight=700, fill=WHITE)


def guide_lines(art):
    # Both side panels share the input port on the already approved model diagram.
    art.path("M670 399 H144 V541.7 M130 541.7 H148.4", "#263b4a", width=0.9, arrow=True)
    art.dot(144, 541.7, 1.6, "#263b4a")
    art.path("M11 672 H129 M129 672 L145 663 H158", "#e2eff0", width=0.8)
    art.path("M132 670.5 L145 663 H158", MUTED, width=0.65)
    art.label(160, 665.5, "Hit line", 6.2, weight=700, fill=MUTED)
    art.path("M671 672 H789", "#e2eff0", width=0.8)
    art.path("M623.5 672 V725 H496 V733", "#263b4a", width=0.9, arrow=True)
    art.path("M623.5 725 H694 V733", "#263b4a", width=0.9, arrow=True)
    art.dot(623.5, 725, 1.4, "#263b4a")


def footer(art):
    art.path("M10 972 H790", RULE)
    art.label(14, 984, "Dense Constant Regressor  ·  osu!mania 4K Full pair-best  ·  Score dumps at https://data.ppy.sh/",
              6.7, fill=MUTED)
    art.label(14, 993, "Top 1,000 and top 10,000 (1 Sep 2026)  ·  Random 10,000 (13 Jul, 1 Aug, 1 Sep, 5 Nov 2026)",
              6.7, fill=MUTED)
    art.label(786, 984, "Covers · osu! beatmap listings   /   Chart skin · O2Jam Music & Beat by atturbo555",
              6.7, fill=MUTED, anchor="end")


def place_image(ctx, file, x, y, width, height):
    source = cairo.ImageSurface.create_from_png(str(ASSETS / file))
    scale = min(width / source.get_width(), height / source.get_height())
    ctx.save()
    ctx.translate(x + (width - source.get_width() * scale) / 2, y)
    ctx.scale(scale, scale)
    ctx.set_source_surface(source)
    ctx.paint()
    ctx.restore()


def svg_image(file, x, y, width, height):
    data = b64encode((ASSETS / file).read_bytes()).decode("ascii")
    return (f'<image x="{x}" y="{y}" width="{width}" height="{height}" '
            f'preserveAspectRatio="xMidYMin meet" xlink:href="data:image/png;base64,{data}"/>')


def write_poster_svg(sections, overlay):
    ET.register_namespace("", SVG_NS)
    model = ET.parse(ASSETS / "model_paths.svg").getroot()
    model.set("id", "poster-model-paths")
    for attr, value in zip(("x", "y", "width", "height"), MODEL_BOX):
        model.set(attr, str(value))
    for style in model.iter(f"{{{SVG_NS}}}style"):
        style.text = re.sub(
            r"([^{}]+)\{",
            lambda match: "\n" + ", ".join(
                f"#poster-model-paths {selector.strip()}" for selector in match[1].split(",")
            ) + " {",
            style.text or "",
        )

    def layer(identifier, name, parts):
        return (f'<g id="{identifier}" inkscape:groupmode="layer" inkscape:label="{name}">\n'
                + "\n".join(parts) + "\n</g>")

    layers = [layer(key, name, art.elements) for key, name, art in sections]
    layers.append(layer("center-models", "Model pathways", [ET.tostring(model, encoding="unicode")]))
    layers.append(layer("chart-art", "Chart excerpts and covers", [
        *(svg_image(file + ".png", x, y, width, height) for file, x, y, width, height in SIDE_CHARTS),
        *(svg_image(*image) for image in PAGE_IMAGES[:2]),
    ]))
    layers.append(layer("product-screenshots", "Product screenshots", [
        svg_image(*image) for image in PAGE_IMAGES[2:]
    ]))
    layers.append(layer("guides", "Guide arrows", overlay.elements))
    (ROOT / "Poster.svg").write_text(svg_document("\n".join(layers)), encoding="utf-8")


def main():
    case = json.loads((ASSETS / "full_results.json").read_text(encoding="utf-8"))["case"]
    with P4_METRICS.open(encoding="utf-8", newline="") as stream:
        metrics = {
            row["method"]: {
                "pair_nll": float(row["nll"]),
                "spearman_chart_weighted": float(row["spearman_lw"]),
                "spearman_n_segments": int(row["n_players_spearman"]),
                "test_pairs": int(row["n_comparisons"]),
                "test_charts": int(row["n_test_charts"]),
            }
            for row in DictReader(stream)
            if row["convention"] == "pair"
        }
    sections = []
    for key, name, draw, args in (
        ("header", "Page and header", header, ()),
        ("comparison", "Player comparison", player_comparison, (case,)),
        ("likelihood", "Pairwise NLL", likelihood, ()),
        ("results", "Results and card captions", results, (metrics,)),
        ("footer", "Footer", footer, ()),
    ):
        section = Artwork()
        draw(section, *args)
        sections.append((key, name, section))
    art, overlay = Artwork(), Artwork()
    art.elements = [element for _, _, section in sections for element in section.elements]
    guide_lines(overlay)

    with TemporaryDirectory(prefix="dcr-poster-") as tmp:
        diagrams = [(ASSETS / "model_paths.svg", *MODEL_BOX)]
        for file, x, y, width, height in SIDE_CHARTS:
            svg = Path(tmp) / (file + ".svg")
            subprocess.run(["pdftocairo", "-svg", str(ASSETS / (file + ".pdf")), str(svg)], check=True)
            diagrams.append((svg, x, y, width, height))
        mm_to_pt = 72 / 25.4
        with cairo.PDFSurface(str(ROOT / "Poster.pdf"), 800 * mm_to_pt, 1000 * mm_to_pt) as page:
            page.set_metadata(cairo.PDF_METADATA_TITLE, "Which Chart Is Harder?")
            page.set_metadata(cairo.PDF_METADATA_AUTHOR, "CHU Wenhao and WANG Xiangqian")
            ctx = cairo.Context(page)
            ctx.scale(mm_to_pt, mm_to_pt)
            art.render(ctx)
            for path, x, y, width, height in diagrams:
                render_svg(ctx, Rsvg.Handle.new_from_file(str(path)), x, y, width, height)
            for image in PAGE_IMAGES:
                place_image(ctx, *image)
            overlay.render(ctx)
    write_poster_svg(sections, overlay)


if __name__ == "__main__":
    main()
