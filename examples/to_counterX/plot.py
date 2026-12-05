"""Summarise the counterfactual statistics of every .stats file in a folder as two tables.

Usage: python plot.py [folder]   (folder defaults to the out/ next to this script)
Writes the tables to results_<month>_<day>_<hour>_<minute>_<second>.pdf next to this script
and opens it in Adobe Acrobat.
One row per dataset; times are mean solver seconds, counts are numbers of examples.
"""
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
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
    out = {}
    for kind, short in (("Individual", "Ind"), ("Global", "Glob")):
        classes = sorted(int(m.group(1)) for k in stats if (m := re.fullmatch(kind + r"Class(\d+)MeanSolverTime", k)))
        for c in classes:
            out[f"{short} time c{c}"] = float(stats[f"{kind}Class{c}MeanSolverTime"])
        out[f"{short} time"] = float(stats[f"{kind}MeanSolverTime"]) if f"{kind}MeanSolverTime" in stats else None
        for name in ("Examples", "Optimal", "Infeasible", "Unknown"):
            value = stats.get(kind + name)
            out[f"{short} {name.lower()}"] = int(value) if value is not None else None
    return out


here = Path(__file__).resolve().parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else here / "out"
table = pd.DataFrame({p.stem: row(read_stats(p)) for p in sorted(folder.glob("*.stats"))}).T
table = table[[c for c in table.columns if c.startswith("Ind")] + [c for c in table.columns if c.startswith("Glob")]]
counts = [c for c in table.columns if "time" not in c]
table[counts] = table[counts].astype("Int64")  # whole numbers, with "-" for a missing file
table.index.name = "dataset"

fig, axes = plt.subplots(2, 1, figsize=(16, 2 * (0.3 * len(table) + 1.5)))
fig.suptitle(f"Counterfactual results ({folder.name})", fontsize=12)
for ax, (kind, short) in zip(axes, (("Individual", "Ind"), ("Global", "Glob"))):
    subset = table[[c for c in table.columns if c.startswith(short)]]
    cells = [[("-" if pd.isna(v) else f"{v:.2f}" if isinstance(v, float) else str(v)) for v in r] for r in subset.itertuples(index=False)]
    headers = [c.replace(" ", "\n", 1) for c in subset.columns]  # "Ind\ntime c0": narrower columns
    ax.axis("off")
    ax.set_title(kind, fontsize=12)
    grid = ax.table(cellText=cells, rowLabels=list(subset.index), colLabels=headers, loc="center", cellLoc="center")
    grid.auto_set_font_size(False)
    grid.set_fontsize(8)
    grid.scale(1, 1.4)
    for (r, c), cell in grid.get_celld().items():
        if r == 0:
            cell.set_height(cell.get_height() * 2)  # two-line headers
            cell.set_text_props(weight="bold")

pdf = here / f"results_{datetime.now():%m_%d_%H_%M_%S}.pdf"
fig.savefig(pdf, bbox_inches="tight")
print(f"Wrote {pdf.resolve()}")
subprocess.run(["open", "-a", "Adobe Acrobat", str(pdf)])
