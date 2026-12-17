"""Summarise counterfactual statistics in eight PDF pages: per method, its problem, then its table.

Usage: python plot.py [folder]   (folder defaults to OUT_FOLDER below)
Writes the tables to PDFs/results_<month>_<day>_<hour>_<minute>_<second>.pdf next to this script
and opens it in Adobe Acrobat, or the default PDF viewer if Acrobat is unavailable.
Methods: individual, global (single input), global multi-input, and budgeted global.
Each table follows a page giving its problem's input, output and formal definition.
One row per .stats file, i.e. per run.sh run: dataset, key and seed. The first two pages report mean solver seconds, mean changed
features/weights overall and by true class, and solver status counts. Change means
include solved examples only, including feasible results without proved optimality.
Both split the inputs by status: optimal, feasible (a counterfactual
found but not proved optimal), infeasible, and unknown.
The third reports one shared solve over all sampled inputs, with one shared weight
change count and no per-class averages. The fourth maximizes the number of flipped
inputs under a weight budget, showing achieved flips and their upper bound.
Every page includes the trained network's total weight count (including zeros,
excluding biases). Each page title gives the number of inputs per true class, such as
"20 class 0 + 20 class 1 inputs" (a range when datasets differ), and each dataset label gives its size as instances (training plus test)
times features, as the pipeline logged them. Missing or unreported values are shown
as "-". Recorded budget settings are shown even when the budgeted solve has not yet
reported a result, unless its time limit was 0. A method skipped with a time limit
of 0 reports nothing, so its page shows "-" for that dataset.
"""

# Folder of .stats files read when none is given on the command line.
# A relative path is taken from this script's folder; an absolute path is used as is.
OUT_FOLDER = "out"

import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

# Report generation only writes files; it must also work without a GUI session.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd


DATASET_SIZE = re.compile(r"C Number of (training examples|test examples|features): (\d+)")

# Each method's problem, shown on the page before its table: input, output, formal
# definition, and how the pipeline solves it. Notation follows Paper/paper/paper.tex.
PROBLEMS = {
    "Ind": (r"network $f_W$ (fixed), input $x \in \mathbb{Z}^n$, allowed values $D_i$ of each feature $i$",
            r"input $x'$ with a different prediction, changing the fewest features",
            r"$\min_{x' \in D_1 \times \cdots \times D_n}\ |\{\,i : x'_i \neq x_i\,\}|"
            r"\quad \mathrm{s.t.} \quad f_W(x') \neq f_W(x)$",
            "One solve per sampled input. Binary features may take either value; "
            "other features, any value seen in the dataset."),
    "Glob": (r"network $f_W$, input $x$ (fixed)",
             r"weights $W'$ that change the prediction for $x$, changing the fewest weights",
             r"$\min_{W' \in \{-1,0,1\}^N}\ \|W' - W\|_0"
             r"\quad \mathrm{s.t.} \quad f_{W'}(x) \neq f_W(x)$",
             "One solve per sampled input."),
    "Multi": (r"network $f_W$, inputs $x^{(1)}, \ldots, x^{(m)}$ (fixed)",
              r"one set of weights $W'$ that changes every input's prediction, changing the fewest weights",
              r"$\min_{W' \in \{-1,0,1\}^N}\ \|W' - W\|_0"
              r"\quad \mathrm{s.t.} \quad f_{W'}(x^{(r)}) \neq f_W(x^{(r)}),\ r = 1, \ldots, m$",
              "One solve for all sampled inputs together."),
    "Budget": (r"network $f_W$, inputs $x^{(1)}, \ldots, x^{(m)}$ (fixed), weight budget $K$",
               r"one set of weights $W'$, changing at most $K$ weights, that changes the most predictions",
               r"$\max_{W' \in \{-1,0,1\}^N}\ |\{\,r : f_{W'}(x^{(r)}) \neq f_W(x^{(r)})\,\}|"
               r"\quad \mathrm{s.t.} \quad \|W' - W\|_0 \leq K$",
               r"One solve for all sampled inputs together. In exact mode, $\|W' - W\|_0 = K$."),
}
NOTATION = (r"$f_W$: the trained network, with weights $W \in \{-1,0,1\}^N$ ($N$ = network weights); "
            r"biases and architecture stay fixed.    $\|W' - W\|_0$: the number of changed weights.")


def problem_page(title, short, size):
    """A page giving a method's problem: input, output and formal definition."""
    given, wanted, definition, how = PROBLEMS[short]
    fig = plt.figure(figsize=size)
    inches = size[1]
    fig.suptitle(title, fontsize=14, y=0.97)
    top = 1 - 1.4 / inches
    for row, (label, text, fontsize) in enumerate((("Input", given, 13), ("Output", wanted, 13),
                                                   ("Definition", definition, 15))):
        y = top - 0.8 * row / inches
        fig.text(0.1, y, label, fontsize=13, weight="bold", va="center")
        fig.text(0.2, y, text, fontsize=fontsize, va="center")
    fig.text(0.2, top - 2.6 / inches, how, fontsize=11, va="center")
    fig.text(0.5, 0.03, NOTATION, ha="center", fontsize=9)
    return fig


def read_stats(path):
    """Read S records, using recorded P budget settings when result metadata is absent.

    The dataset size comes from the C lines the pipeline logs while reading the data.
    """
    stats, parameters, sizes = {}, {}, {}
    for line in path.read_text().splitlines():
        if match := DATASET_SIZE.fullmatch(line.strip()):
            sizes[match.group(1)] = int(match.group(2))
            continue
        parts = line.split(maxsplit=2)
        if len(parts) != 3:
            continue
        tag, name, value = parts
        if tag == "S":
            stats[name] = value
        elif tag == "P" and name in ("global_budgeted_k", "global_budgeted_exact",
                                     "global_budgeted_time_limit"):
            parameters[name] = value
    # A time limit of 0 means the budgeted method was skipped: show no budget settings.
    if parameters.pop("global_budgeted_time_limit", None) in ("0", "0.0"):
        parameters.clear()
    if "global_budgeted_k" in parameters:
        stats.setdefault("GlobalBudgetedWeightBudget", parameters["global_budgeted_k"])
    mode = {"0": "at_most", "1": "exact", "false": "at_most", "true": "exact"}.get(
        parameters.get("global_budgeted_exact"))
    if mode is not None:
        stats.setdefault("GlobalBudgetedBudgetMode", mode)
    if "training examples" in sizes and "test examples" in sizes:
        stats.setdefault("DatasetInstances", str(sizes["training examples"] + sizes["test examples"]))
    if "features" in sizes:
        stats.setdefault("DatasetFeatures", str(sizes["features"]))
    return stats


def class_counts(record):
    """Count a shared-solve record's inputs by true class; empty if missing or unreadable."""
    try:
        return dict(Counter(int(c) for c in json.loads(record)["classes"]))
    except (TypeError, ValueError, KeyError):
        return {}


def row(stats):
    out = {"network weights": pd.to_numeric(stats.get("NetworkWeights"), errors="coerce"),
           "instances": pd.to_numeric(stats.get("DatasetInstances"), errors="coerce"),
           "features": pd.to_numeric(stats.get("DatasetFeatures"), errors="coerce")}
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
        for m in filter(None, (re.fullmatch(kind + r"Class(-?\d+)Examples", k) for k in stats)):
            out[f"{short} inputs c{m.group(1)}"] = pd.to_numeric(stats[m.group(0)], errors="coerce")
        for name in ("Examples", "Optimal", "Infeasible", "Unknown"):
            out[f"{short} {name.lower()}"] = pd.to_numeric(stats.get(kind + name), errors="coerce")
        # Solved counts every returned counterfactual; those not proved optimal are only feasible.
        out[f"{short} feasible"] = (pd.to_numeric(stats.get(kind + "Solved"), errors="coerce")
                                    - out[f"{short} optimal"])
    for name, label in (("Inputs", "inputs"), ("ChangedWeights", "changed weights"),
                        ("ObjectiveBound", "lower bound"), ("SolverTime", "solver time"),
                        ("Runtime", "elapsed time")):
        out[f"Multi {label}"] = pd.to_numeric(stats.get(f"GlobalMultiple{name}"), errors="coerce")
    for short, name in (("Multi", "GlobalMultiple"), ("Budget", "GlobalBudgeted")):
        for c, count in class_counts(stats.get(f"{name}Counterfactual")).items():
            out[f"{short} inputs c{c}"] = count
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


def dataset_label(name, instances, features):
    """Name a table row with its dataset size, as "name (instances × features)"."""
    if pd.isna(instances) or pd.isna(features):
        return name
    return f"{name} ({int(instances)} × {int(features)})"


def inputs_label(table, short, total):
    """Give a page title's inputs per true class, as "(20 class 0 + 20 class 1 inputs)".

    A count that differs between datasets shows as a range, such as "20–30 class 0".
    Logs without per-class counts fall back to the total column, as "(40 inputs)".
    """
    def span(column):
        counts = sorted({int(n) for n in table.reindex(columns=[column]).iloc[:, 0] if not pd.isna(n)})
        if not counts:
            return None
        return str(counts[0]) if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"

    prefix = f"{short} inputs c"
    classes = sorted(int(c[len(prefix):]) for c in table.columns if c.startswith(prefix))
    parts = [f"{n} class {c}" for c in classes if (n := span(prefix + str(c)))]
    if parts:
        return f" ({' + '.join(parts)} inputs)"
    n = span(total)
    return "" if n is None else f" ({n} input{'' if n == '1' else 's'})"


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
    inputs_column = {"Ind": "Ind examples", "Glob": "Glob examples",
                     "Multi": "Multi inputs", "Budget": "Budget inputs"}
    labels = [dataset_label(name, *sizes) for name, sizes in
              zip(table.index, table.reindex(columns=["instances", "features"]).itertuples(index=False))]
    size = (16, max(6, 0.3 * len(table) + 1.5))
    with PdfPages(pdf) as report:
        for title, short, note in pages:
            fig = problem_page(title, short, size)
            report.savefig(fig)
            plt.close(fig)
            title += inputs_label(table, short, inputs_column[short])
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
                # Solved inputs split into proved optimal and only feasible, so the four
                # status columns add up to the inputs given in the title.
                statuses = (("optimal", "Optimal"), ("feasible", "Feasible\n(not proved\noptimal)"),
                            ("infeasible", "Infeasible"), ("unknown", "Unknown"))
                columns = ([f"{short} time c{c}" for c in classes]
                           + [f"{short} time"]
                           + [f"{short} mean changes c{c}" for c in classes]
                           + [f"{short} mean changes"]
                           + [f"{short} {name}" for name, _ in statuses])
                unit = "features" if short == "Ind" else "weights"
                headers = ([f"Class {c}\nmean time (s)" for c in classes]
                           + ["Mean solver\ntime (s)"]
                           + [f"Class {c}\nmean changed\n{unit}" for c in classes]
                           + [f"Overall\nmean changed\n{unit}"]
                           + [header for _, header in statuses])
            columns = ["network weights"] + columns
            headers = ["Network\nweights"] + headers
            subset = table.reindex(columns=columns)
            fig, ax = plt.subplots(figsize=size)
            fig.subplots_adjust(left=0.02, right=0.98, top=0.82, bottom=0.08)
            fig.suptitle(title, fontsize=14, y=0.97)
            fig.text(0.5, 0.91, f"{folder.name} | {note}", ha="center", fontsize=9)
            metadata_note = "Network weights include zero-valued entries and exclude biases."
            if short == "Budget":
                metadata_note += " Budget settings can appear before a result is available."
            fig.text(0.5, 0.87, metadata_note, ha="center", fontsize=8)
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
                # The dataset is an ordinary first column, not a row label, because
                # loc="center" centres only the ordinary columns on the page.
                cells = [[label] + [cell_value(value, column) for column, value in zip(columns, values)]
                         for label, values in zip(labels, subset.itertuples(index=False, name=None))]
                grid = ax.table(cellText=cells, colLabels=["Dataset"] + headers,
                                loc="center", cellLoc="center")
                grid.auto_set_font_size(False)
                grid.set_fontsize(9)
                # Size each column to its widest text instead of stretching all columns
                # equally across the page.
                grid.auto_set_column_width(list(range(len(columns) + 1)))
                grid.scale(1, 1.4)
                for (r, c), cell in grid.get_celld().items():
                    if r == 0:
                        cell.set_height(cell.get_height() * (2 if short in ("Multi", "Budget") else 2.6))
                        cell.set_text_props(weight="bold")
                    elif c == 0:
                        # Padding is a fraction of the cell width, so the wide dataset
                        # column needs less of it.
                        cell.PAD = 0.03
                        cell.set_text_props(ha="left")
            report.savefig(fig)
            plt.close(fig)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    here = Path(__file__).resolve().parent
    folder = Path(args[0]) if args else here / OUT_FOLDER
    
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
