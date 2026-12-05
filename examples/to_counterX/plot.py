"""Summarise counterfactual statistics in four PDF pages, one table per method.

Usage: python plot.py [folder]   (folder defaults to the out/ next to this script)
Writes the tables to PDFs/results_<month>_<day>_<hour>_<minute>_<second>.pdf next to this script
and opens it in Adobe Acrobat, or the default PDF viewer if Acrobat is unavailable.
Pages: individual, global (single input), global multi-input, and budgeted global.
One row per dataset. The first two pages report mean solver seconds, mean changed
features/weights overall and by true class, and counts of examples. Change means
include solved examples only, including feasible results without proved optimality.
The third reports one shared solve over all sampled inputs, with one shared weight
change count and no per-class averages. The fourth maximizes the number of flipped
inputs under a weight budget, showing achieved flips and their upper bound.
Every page includes the trained network's
total weight count (including zeros, excluding biases). Missing or unreported
values are shown as "-".
"""
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


def read_stats(path):
    """The "S name value" records of one .stats file, as a dict."""
    stats = {}
    for line in path.read_text().splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) == 3 and parts[0] == "S":
            stats[parts[1]] = parts[2]
    return stats


def row(stats):
    out = {"network weights": pd.to_numeric(stats.get("NetworkWeights"), errors="coerce")}
    for kind, short, unit in (("Individual", "Ind", "Features"), ("Global", "Glob", "Weights")):
        class_pattern = kind + rf"Class(-?\d+)(?:MeanSolverTime|MeanChanged{unit})"
        classes = sorted({int(m.group(1)) for k in stats if (m := re.fullmatch(class_pattern, k))})
        for c in classes:
            out[f"{short} time c{c}"] = pd.to_numeric(stats.get(f"{kind}Class{c}MeanSolverTime"), errors="coerce")
            out[f"{short} mean changes c{c}"] = pd.to_numeric(
                stats.get(f"{kind}Class{c}MeanChanged{unit}"), errors="coerce"
            )
        out[f"{short} time"] = pd.to_numeric(stats.get(f"{kind}MeanSolverTime"), errors="coerce")
        out[f"{short} mean changes"] = pd.to_numeric(stats.get(f"{kind}MeanChanged{unit}"), errors="coerce")
        for name in ("Examples", "Optimal", "Infeasible", "Unknown"):
            out[f"{short} {name.lower()}"] = pd.to_numeric(stats.get(kind + name), errors="coerce")
    for name, label in (("Inputs", "inputs"), ("ChangedWeights", "changed weights"),
                        ("ObjectiveBound", "lower bound"), ("SolverTime", "solver time"),
                        ("Runtime", "elapsed time")):
        out[f"Multi {label}"] = pd.to_numeric(stats.get(f"GlobalMultiple{name}"), errors="coerce")
    status = stats.get("GlobalMultipleStatus")
    out["Multi status"] = None if status in (None, "NA") else status
    for name, label in (("Inputs", "inputs"), ("WeightBudget", "budget"),
                        ("FlippedInputs", "flipped inputs"), ("FlipRate", "flip rate"),
                        ("ChangedWeights", "changed weights"), ("ObjectiveBound", "upper bound"),
                        ("SolverTime", "solver time"), ("Runtime", "elapsed time")):
        out[f"Budget {label}"] = pd.to_numeric(stats.get(f"GlobalBudgeted{name}"), errors="coerce")
    for name, label in (("Status", "status"), ("BudgetMode", "mode")):
        value = stats.get(f"GlobalBudgeted{name}")
        out[f"Budget {label}"] = None if value in (None, "NA") else value
    return out


def cell_value(value, column):
    if pd.isna(value):
        return "-"
    if column.endswith("status"):
        return str(value)
    if column.endswith("mode"):
        return {"at_most": "at most", "exact": "exactly"}.get(value, str(value))
    if column.endswith("flip rate"):
        return f"{100 * value:.1f}%"
    if "time" in column or "mean changes" in column:
        return f"{value:.2f}"
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def write_report(folder, pdf):
    """Write exactly one page per method, including datasets with missing results."""
    table = pd.DataFrame.from_dict(
        {p.stem: row(read_stats(p)) for p in sorted(folder.glob("*.stats"))}, orient="index"
    )
    table.index.name = "dataset"
    pages = (
        ("Individual counterfactual explanations", "Ind",
         "Mean times include all solver calls; mean changes include returned counterfactuals only."),
        ("Global counterfactual explanations (single input)", "Glob",
         "Mean times include all solver calls; mean changes include returned counterfactuals only."),
        ("Global multi-input counterfactual explanations", "Multi",
         "One shared solve per dataset; changed weights are minimal only when status is Optimal."),
        ("Budgeted global counterfactual explanations", "Budget",
         "One shared solve per dataset; achieved flips are maximal only when status is Optimal."),
    )
    with PdfPages(pdf) as report:
        for title, short, note in pages:
            if short == "Multi":
                columns = [f"Multi {name}" for name in
                           ("inputs", "status", "changed weights", "lower bound", "solver time", "elapsed time")]
                headers = ["Inputs", "Status", "Shared changed\nweights", "Lower\nbound",
                           "Solver time\n(s)", "Elapsed time\n(s)"]
            elif short == "Budget":
                columns = [f"Budget {name}" for name in
                           ("budget", "mode", "inputs", "status", "flipped inputs", "flip rate",
                            "changed weights", "upper bound", "solver time", "elapsed time")]
                headers = ["Weight budget\n(k)", "Budget\nmode", "Inputs", "Status",
                           "Achieved\nflips", "Flipped\ninputs (%)", "Shared changed\nweights",
                           "Upper bound\non flips", "Solver time\n(s)", "Elapsed time\n(s)"]
            else:
                classes = sorted(int(c.split(" time c")[1]) for c in table.columns
                                 if c.startswith(f"{short} time c"))
                columns = ([f"{short} time c{c}" for c in classes]
                           + [f"{short} time"]
                           + [f"{short} mean changes c{c}" for c in classes]
                           + [f"{short} {name}" for name in ("mean changes", "examples", "optimal", "infeasible", "unknown")])
                unit = "features" if short == "Ind" else "weights"
                headers = ([f"Class {c}\nmean time (s)" for c in classes]
                           + ["Mean solver\ntime (s)"]
                           + [f"Class {c}\nmean changed\n{unit}" for c in classes]
                           + [f"Overall\nmean changed\n{unit}", "Examples", "Optimal", "Infeasible", "Unknown"])
            columns = ["network weights"] + columns
            headers = ["Network\nweights"] + headers
            subset = table.reindex(columns=columns)
            fig, ax = plt.subplots(figsize=(16, max(6, 0.3 * len(table) + 1.5)))
            fig.subplots_adjust(left=0.16, right=0.98, top=0.82, bottom=0.08)
            fig.suptitle(title, fontsize=14, y=0.97)
            fig.text(0.5, 0.91, f"{folder.name} | {note}", ha="center", fontsize=9)
            fig.text(0.5, 0.87, "Network weights include zero-valued entries and exclude biases.",
                     ha="center", fontsize=8)
            if short == "Budget":
                footer = ("Flips compare predictions with the original network; feasible flip counts "
                          "may improve. Weight changes are not minimized.")
            elif short == "Multi":
                footer = "Shared weights serve all classes; no per-class averages are recorded."
            else:
                footer = "Class columns use true labels; feasible counterfactuals need not be minimal."
            fig.text(0.5, 0.03, f"{footer}   - = missing or unreported", ha="center", fontsize=8)
            ax.axis("off")
            if subset.empty:
                ax.text(0.5, 0.5, "No .stats files found.", ha="center", va="center", transform=ax.transAxes)
            else:
                cells = [[cell_value(value, column) for column, value in zip(columns, values)]
                         for values in subset.itertuples(index=False, name=None)]
                grid = ax.table(cellText=cells, rowLabels=list(subset.index), colLabels=headers,
                                loc="center", cellLoc="center")
                grid.auto_set_font_size(False)
                grid.set_fontsize(9)
                grid.scale(1, 1.4)
                for (r, c), cell in grid.get_celld().items():
                    if r == 0:
                        cell.set_height(cell.get_height() * (2 if short in ("Multi", "Budget") else 2.6))
                        cell.set_text_props(weight="bold")
            report.savefig(fig)
            plt.close(fig)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    here = Path(__file__).resolve().parent
    folder = Path(args[0]) if args else here / "out"
    pdf_folder = here / "PDFs"
    pdf_folder.mkdir(exist_ok=True)
    pdf = pdf_folder / f"results_{datetime.now():%m_%d_%H_%M_%S}.pdf"
    write_report(folder, pdf)
    print(f"Wrote {pdf.resolve()}")
    opened = subprocess.run(["open", "-a", "Adobe Acrobat", str(pdf)], stderr=subprocess.DEVNULL)
    if opened.returncode:
        opened = subprocess.run(["open", str(pdf)], stderr=subprocess.DEVNULL)
        if opened.returncode:
            print("Could not open a PDF viewer automatically; the report was saved successfully.")


if __name__ == "__main__":
    main()
