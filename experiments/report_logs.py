"""Generate one PDF per counterX experiment log, without loading a model or solver.

Usage: python experiments/report_logs.py [LOG_OR_DIRECTORY ...]
PDFs are saved beside their input logs unless --output-dir is specified.
Only reportlab is needed beyond the Python standard library.
"""

import argparse
from collections import Counter
import glob
from html import escape
import math
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

if __package__:
    from .log_statistics import analyze_log, is_optimal_result, read_log
else:
    from log_statistics import analyze_log, is_optimal_result, read_log


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("model_counterfactual", "individual_counterfactual")
NAMES = ("Model (weights)", "Individual (inputs)")
INK = "#172D45"
MUTED = "#56677B"
BLUE = "#137C91"
ORANGE = "#C56A20"
PALE = "#EDF4F7"


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def number(value, digits=2):
    if not finite(value):
        return "N/A"
    if value == int(value):
        return f"{value:,.0f}"
    if 0 < abs(value) < 0.01:
        return f"{value:.3g}"
    return f"{value:,.{digits}f}"


def percent(value):
    return f"{100 * value:.1f}%" if finite(value) else "N/A"


def fraction(count, denominator):
    if not finite(count) or not finite(denominator) or denominator == 0:
        return "N/A"
    return f"{number(count)} / {number(denominator)} ({percent(count / denominator)})"


def span(summary, low="min", high="max"):
    if summary.get(low) is None or summary.get(high) is None:
        return "N/A"
    return f"{number(summary[low])} - {number(summary[high])}"


def classes(counts):
    if not isinstance(counts, dict) or not counts:
        return "N/A"
    total = sum(v for v in counts.values() if finite(v))
    return "; ".join(f"{key}: {number(value)} ({percent(value / total) if total and finite(value) else 'N/A'})"
                     for key, value in counts.items())


def load_pdf_tools():
    # Lazy import lets --help and parser-only use work without reportlab installed.
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                       Table, TableStyle, PageBreak)
        from reportlab.graphics.shapes import Drawing, Rect, String, Line, PolyLine
    except ImportError as error:
        raise RuntimeError("PDF generation requires reportlab. Install it with: "
                           "python -m pip install -r experiments/requirements-reports.txt") from error
    return locals()


def write_pdf(log, analysis, destination):
    """Render a report, usually three pages or one when no CF results exist."""
    api = load_pdf_tools()
    colors, A4 = api["colors"], api["A4"]
    Paragraph, Table, TableStyle = api["Paragraph"], api["Table"], api["TableStyle"]
    Spacer, PageBreak = api["Spacer"], api["PageBreak"]
    Drawing, Rect, String = api["Drawing"], api["Rect"], api["String"]
    Line, PolyLine = api["Line"], api["PolyLine"]
    color = colors.HexColor
    width = A4[0] - 84
    style = api["ParagraphStyle"]("body", fontName="Helvetica", fontSize=9,
                                   leading=12, textColor=color(INK), spaceAfter=5)
    small = api["ParagraphStyle"]("small", parent=style, fontSize=8, leading=10,
                                   textColor=color(MUTED))
    heading = api["ParagraphStyle"]("heading", parent=style, fontName="Helvetica-Bold",
                                     fontSize=13, leading=17, spaceBefore=12, spaceAfter=7)
    title = api["ParagraphStyle"]("title", parent=heading, fontSize=26, leading=30,
                                   spaceBefore=0, spaceAfter=7)
    cell_style = api["ParagraphStyle"]("cell", parent=style, fontSize=8, leading=10,
                                        spaceAfter=0)
    header_style = api["ParagraphStyle"]("headercell", parent=cell_style,
                                          textColor=colors.white, fontName="Helvetica-Bold")

    def p(text, which=style):
        return Paragraph(escape(str(text)), which)

    def table(rows, widths=None):
        cells = [[p(value, header_style if i == 0 else cell_style) for value in row]
                 for i, row in enumerate(rows)]
        t = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), color(INK)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, color(PALE)]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return t

    def compare(rows):
        return table([["Statistic", *NAMES], *rows], [width * .42, width * .29, width * .29])

    context, predictive = analysis["context"], analysis["predictive"]
    methods = [analysis["methods"][key] for key in METHODS]
    dataset = context["dataset"]
    story = [p(dataset, title), p("DATASET EXPERIMENT REPORT", small)]
    status = context["status"]
    story.append(p(f"Run: {status}  |  Planned counterfactual sample: {number(context['planned'])} rows per method"))
    if status != "complete":
        story.append(p("This run is incomplete or failed. All results below describe only the records available in this log.", small))
    story.append(table([
        ["Dataset", "Training split", "Test split"],
        [f"{number(context['examples'])} examples; {number(context['features'])} features",
         f"{number(context['train_examples'])} examples", f"{number(context['test_examples'])} examples"],
        [classes(context["class_counts"]), classes(context["train_class_counts"]),
         classes(context["test_class_counts"])],
    ], [width / 3] * 3))
    story.append(p("Predictive quality", heading))
    gap = predictive.get("generalization_gap")
    story.append(table([
        ["Metric", "Value", "Metric", "Value"],
        ["Training accuracy", percent(predictive.get("train_accuracy")), "Test accuracy", percent(predictive.get("test_accuracy"))],
        ["Balanced test accuracy", percent(predictive.get("test_balanced_accuracy")), "Worst test-class accuracy", percent(predictive.get("test_worst_class_accuracy"))],
        ["Train - test gap", f"{100 * gap:.1f} pp" if finite(gap) else "N/A", "Training elapsed", f"{number(predictive.get('training_seconds'))} s"],
        ["Training solver status", predictive.get("training_status") or "N/A", "CF limit per example", f"{number(context.get('cf_time_limit'))} s"],
    ], [width * .29, width * .21, width * .29, width * .21]))
    has_cf = any(m["recorded"] for m in methods)
    story.append(p("Counterfactual overview", heading))
    if has_cf:
        rows = [
            ["Recorded / planned", *[f"{number(m['recorded'])} / {number(m['planned'])}" for m in methods]],
            ["Solution found", *[fraction(m["counts"]["solution"], m["recorded"]) for m in methods]],
            ["Proven optimal", *[fraction(m["counts"]["optimal"], m["recorded"]) for m in methods]],
            ["Feasible, not proved optimal", *[number(m["counts"]["feasible"]) for m in methods]],
            ["Proven infeasible / unresolved", *[f"{number(m['counts']['infeasible'])} / {number(m['counts']['unresolved'])}" for m in methods]],
            ["Time limit reached (overlaps statuses)", *[number(m["counts"]["timeout"]) for m in methods]],
            ["Optimal changes: mean / median", *[f"{number(m['changes']['optimal']['mean'])} / {number(m['changes']['optimal']['median'])}" for m in methods]],
            ["Optimal changes: range", *[span(m["changes"]["optimal"]) for m in methods]],
            ["Optimal cases needing <=1 / <=2 changes", *[f"{percent(m['changes']['optimal_le1_rate'])} / {percent(m['changes']['optimal_le2_rate'])}" for m in methods]],
            ["Elapsed per example: median / p95 (s)", *[f"{number(m['timing']['total_seconds']['median'])} / {number(m['timing']['total_seconds']['p95'])}" for m in methods]],
        ]
        story.append(compare(rows))
        story.append(Spacer(1, 8))
        story.append(p("Model changes count weights (biases stay fixed). Individual changes count encoded input coordinates. These are different units. Minimum-change statistics include proven-optimal solutions only.", small))
    else:
        story.append(p("No counterfactual results were recorded. Missing evaluations are not counted as failed searches or as proven infeasible."))
    if analysis["warnings"]:
        story.append(p("Data notes: " + " ".join(analysis["warnings"][:3]), small))
    # Retain the actual final diagnostic, not library chatter captured before it.
    diagnostics = [c for c in log["comments"] if re.search(r"\b\w*(?:Error|Exception):|interrupted|no feasible network", c)]
    if status != "complete" and diagnostics:
        story.append(p("Run diagnostic: " + diagnostics[-1][-900:], small))

    if has_cf:
        story.extend([PageBreak(), p("Changes and computational cost", title)])
        story.append(p("Change distributions use proven-optimal cases; elapsed times include all recorded outcomes with a valid timing measurement.", small))

        def histogram(key, label, fill):
            rows = log["examples"][key]
            values = [r["changed_count"] for r in rows
                      if is_optimal_result(r)]
            w, h = width / 2 - 7, 159
            drawing = Drawing(w, h)
            drawing.add(String(0, h - 12, label, fontName="Helvetica-Bold", fontSize=10, fillColor=color(INK)))
            drawing.add(String(0, h - 27, f"Optimal cases: n={len(values)}", fontSize=8, fillColor=color(MUTED)))
            if not values:
                drawing.add(String(6, 70, "No per-example optimal results", fontSize=9, fillColor=color(MUTED)))
                return drawing
            counts = Counter(values)
            keys = sorted(counts)
            # At most 12 bars; preserve counts with explicit interval labels.
            if len(keys) > 12:
                step = max(1, math.ceil((max(keys) - min(keys) + 1) / 12))
                base = min(keys)
                bins = Counter({})
                for value, count in counts.items():
                    bins[int((value - base) // step)] += count
                labels = [f"{number(base + b * step)}-{number(base + (b + 1) * step - 1)}" for b in sorted(bins)]
                heights = [bins[b] for b in sorted(bins)]
            else:
                labels, heights = [number(k) for k in keys], [counts[k] for k in keys]
            left, bottom, plot_w, plot_h = 8, 24, w - 16, 86
            step = plot_w / len(labels)
            for i, (label_value, count) in enumerate(zip(labels, heights)):
                bar_h = plot_h * count / max(heights)
                x = left + i * step + step * .14
                drawing.add(Rect(x, bottom, step * .72, bar_h, fillColor=color(fill), strokeColor=None))
                drawing.add(String(x + step * .36, bottom + bar_h + 4, str(count), fontSize=8, textAnchor="middle", fillColor=color(INK)))
                drawing.add(String(x + step * .36, 11, label_value, fontSize=7, textAnchor="middle", fillColor=color(MUTED)))
            drawing.add(Line(left, bottom, w - 8, bottom, strokeColor=color(MUTED), strokeWidth=.5))
            return drawing

        charts = Table([[histogram(METHODS[0], "Changed weights", BLUE),
                         histogram(METHODS[1], "Changed input coordinates", ORANGE)]],
                       colWidths=[width / 2] * 2)
        charts.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 0),
                                   ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(charts)

        def runtime_chart():
            d = Drawing(width, 174)
            d.add(String(0, 161, "Elapsed time distribution", fontName="Helvetica-Bold", fontSize=11, fillColor=color(INK)))
            series = [[r["total_seconds"] for r in log["examples"][key]
                       if finite(r.get("total_seconds")) and r["total_seconds"] >= 0] for key in METHODS]
            if not any(series):
                d.add(String(20, 85, "No per-example elapsed times available", fontSize=10, fillColor=color(MUTED)))
                return d
            maximum = max([v for values in series for v in values] + [.01])
            # log1p preserves zero timings while separating slow tails.
            left, bottom, plot_w, plot_h = 38, 29, width - 49, 98
            def x(value):
                return left + plot_w * math.log1p(value) / math.log1p(maximum * 1.08)
            for fraction_y in [0, .5, 1]:
                y = bottom + plot_h * fraction_y
                d.add(Line(left, y, left + plot_w, y, strokeColor=color("#DCE5EC"), strokeWidth=.5))
                d.add(String(left - 7, y - 3, f"{100 * fraction_y:.0f}%", textAnchor="end", fontSize=8, fillColor=color(MUTED)))
            # Label positions evenly in transformed space to prevent overlap.
            for i in range(5):
                value = math.expm1(math.log1p(maximum * 1.08) * i / 4)
                d.add(String(x(value), 16, number(value), textAnchor="middle", fontSize=8, fillColor=color(MUTED)))
            d.add(String(left + plot_w / 2, 1, "Elapsed seconds (log1p scale)", textAnchor="middle", fontSize=8, fillColor=color(MUTED)))
            for index, (values, fill) in enumerate(zip(series, [BLUE, ORANGE])):
                d.add(String(200 + index * 155, 145, f"{NAMES[index]}: n={len(values)}", fontSize=8, fillColor=color(fill)))
                if values:
                    points = [x(0), bottom]
                    for j, value in enumerate(sorted(values)):
                        points.extend([x(value), bottom + plot_h * j / len(values),
                                       x(value), bottom + plot_h * (j + 1) / len(values)])
                    d.add(PolyLine(points, strokeColor=color(fill), strokeWidth=1.5))
            return d

        story.append(runtime_chart())
        story.append(p("Detailed measurements", heading))
        story.append(compare([
            ["Optimal change measurements (n)", *[number(m["changes"]["optimal"]["count"]) for m in methods]],
            ["Optimal changes: Q1 - Q3", *[span(m["changes"]["optimal"], "q1", "q3") for m in methods]],
            ["Feasible-only changes: mean (n)", *[f"{number(m['changes']['feasible']['mean'])} ({number(m['changes']['feasible']['count'])})" for m in methods]],
            ["Feasible objective - bound: mean (n)", *[f"{number(m['gaps']['mean'])} ({number(m['gaps']['count'])})" for m in methods]],
            ["Elapsed measurements (n)", *[number(m["timing"]["total_seconds"]["count"]) for m in methods]],
            ["Elapsed: mean / maximum (s)", *[f"{number(m['timing']['total_seconds']['mean'])} / {number(m['timing']['total_seconds']['max'])}" for m in methods]],
            ["Elapsed: total (s)", *[number(m["timing"]["total_seconds"]["sum"]) for m in methods]],
            ["Solver time: mean (s), valid n", *[f"{number(m['timing']['solver_seconds']['mean'])}, n={number(m['timing']['solver_seconds']['count'])}" for m in methods]],
            ["Maximum reported solver memory (MiB)", *[f"{number(m['memory']['solver_memory_mib']['max'])}, n={number(m['memory']['solver_memory_mib']['count'])}" for m in methods]],
            ["Maximum per-solve peak memory (MiB)", *[f"{number(m['memory']['peak_memory_mib']['max'])}, n={number(m['memory']['peak_memory_mib']['count'])}" for m in methods]],
        ]))
        story.append(Spacer(1, 8))
        story.append(p("Elapsed time includes explainer construction and the solve call. Solver time excludes that outer overhead. Memory is solver-reported, not whole-process memory. Time-limit cases remain in runtime summaries. Quantiles interpolate linearly between ordered observations.", small))

        story.extend([PageBreak(), p("Class patterns and run details", title)])
        story.append(p("Counterfactual breakdowns", heading))
        group_rows = [["Group", "Method", "Cases", "Solutions", "Optimal", "Mean minimum changes", "Median elapsed (s)"]]
        for field in ["by_class", "by_correctness"]:
            labels = sorted(set().union(*(m[field] for m in methods)))
            for label in labels:
                for name, method in zip(NAMES, methods):
                    subset = method[field].get(label)
                    if not subset:
                        continue
                    group_rows.append([f"Class {label}" if field == "by_class" else f"Originally {label}",
                                       name, number(subset["recorded"]), percent(subset["rates"]["solution"]),
                                       percent(subset["rates"]["optimal"]), number(subset["changes"]["optimal"]["mean"]),
                                       number(subset["timing"]["total_seconds"]["median"])])
        story.append(table(group_rows, [width * f for f in [.18, .19, .10, .12, .10, .16, .15]]))
        story.append(p("Groups use the true class and whether the original prediction matches it. Change means use optimal cases within each group. Each percentage uses that group's recorded cases.", small))
        pairing = analysis["pairing"]
        story.append(p(f"Rows recorded by both methods: {number(pairing['paired_rows'])}; model only: {number(pairing['model_only_rows'])}; individual only: {number(pairing['individual_only_rows'])}. Overall columns use all available rows and may cover different subsets in partial runs.", small))
        story.append(p("Test confusion matrix", heading))
        confusion = predictive.get("test_confusion")
        if isinstance(confusion, list) and confusion and all(isinstance(row, list) for row in confusion):
            matrix = [["True / predicted", *[f"Class {i}" for i in range(len(confusion[0]))]]]
            matrix.extend([[f"Class {i}", *[number(v) for v in row]] for i, row in enumerate(confusion)])
            story.append(table(matrix, [width / len(matrix[0])] * len(matrix[0])))
        else:
            story.append(p("Not available in this log.", small))
        story.append(p("Most frequently changed coordinates", heading))
        freq_columns = []
        for method in methods:
            freq_columns.append([f"{row['label']}: {row['count']} cases" for row in method["change_frequency"][:5]])
        story.append(table([[*NAMES], *[
            [column[i] if i < len(column) else "-" for column in freq_columns]
            for i in range(max([len(column) for column in freq_columns] + [1]))
        ]], [width / 2] * 2))
        story.append(p("Frequency describes the returned solutions, including feasible incumbents. It is not causal importance. Indices are zero-based; model coordinates identify layer, source, and destination.", small))

    story.append(p("Settings and interpretation", heading))
    params = log["parameters"]
    resolved = params.get("training.resolved_parameters") or {}
    if not isinstance(resolved, dict):
        resolved = {}
    settings = [
        ["Training architecture", str(resolved.get("architecture", "N/A")), "Split / CF seed", f"{params.get('split_seed', 'N/A')} / {params.get('counterfactual_seed', 'N/A')}"],
        ["Training time limit", f"{number(resolved.get('timelimit_solver'))} s ({params.get('training_time_mode', 'N/A')})", "Input encoding", str(params.get("counterfactual.feature_values", "N/A"))],
    ]
    story.append(table([["Setting", "Value", "Setting", "Value"], *settings], [width * .24, width * .26, width * .24, width * .26]))
    story.append(Spacer(1, 7))
    story.append(p("Accuracy uses the full splits. Counterfactuals target the original prediction and use a shared sample balanced by true class, not the natural class proportions. Null or nonfinite measurements are excluded, never replaced with zero. N/A means unavailable or no eligible observations. A timeout without a solution is unresolved, not proof of infeasibility.", small))
    if has_cf and analysis["warnings"]:
        story.append(p("Log notes: " + " ".join(analysis["warnings"]), small))
    story.append(p(f"Source: {context['source']}", small))

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(color("#DCE5EC"))
        canvas.line(42, 34, A4[0] - 42, 34)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(color(MUTED))
        canvas.drawString(42, 22, f"counterX  /  {dataset}"[:85])
        canvas.drawRightString(A4[0] - 42, 22, f"{doc.page}")
        canvas.restoreState()

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement preserves an existing report if a new render fails.
    with NamedTemporaryFile(dir=destination.parent, suffix=".pdf", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        doc = api["SimpleDocTemplate"](str(temporary), pagesize=A4, rightMargin=42,
                                       leftMargin=42, topMargin=36, bottomMargin=45,
                                       title=f"{dataset} - counterX experiment report",
                                       author="counterX", pageCompression=1)
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def discover_logs(inputs):
    paths = []
    for item in inputs:
        path = Path(item).expanduser()
        if path.is_dir():
            matches = sorted(path.glob("*.log"))
        elif path.is_file():
            matches = [path]
        else:
            matches = [Path(p) for p in sorted(glob.glob(str(path))) if Path(p).is_file()]
        if not matches:
            raise ValueError(f"No log files found for: {item}")
        paths.extend(p.resolve() for p in matches)
    return list(dict.fromkeys(paths))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", help="Log files, directories, or quoted glob patterns (default: experiments/output/)")
    parser.add_argument("--output-dir", type=Path,
                        help="Destination directory (default: beside each input log)")
    args = parser.parse_args(argv)
    try:
        paths = discover_logs(args.logs or [str(ROOT / "experiments" / "output")])
        load_pdf_tools()
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    errors = 0
    used = set()
    for path in paths:
        try:
            log = read_log(path)
            analysis = analyze_log(log)
            stem = re.sub(r"[^A-Za-z0-9._-]+", "_", analysis["context"]["dataset"]).strip("._") or path.stem
            output_dir = args.output_dir.expanduser() if args.output_dir is not None else path.parent
            # Distinct logs for one dataset must not silently overwrite each other.
            filename, suffix = f"{stem}.pdf", 2
            while str((output_dir / filename).resolve()).casefold() in used:
                filename = f"{stem}_{suffix}.pdf"
                suffix += 1
            destination = output_dir / filename
            used.add(str(destination.resolve()).casefold())
            write_pdf(log, analysis, destination)
            counts = ", ".join(f"{name}={analysis['methods'][name]['recorded']}" for name in METHODS)
            print(f"Created {destination} (run={analysis['context']['status']}; {counts})")
            for warning in analysis["warnings"]:
                print(f"  Note: {warning}", file=sys.stderr)
        except Exception as error:
            # Keep batch processing after renderer-specific failures as well as
            # bad input; atomic write_pdf replacement protects any previous PDF.
            errors += 1
            print(f"Could not report {path}: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
