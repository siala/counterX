"""Check four-method reports, including max-flip bounds and legacy log handling.

Run: .venv/bin/python -B -m unittest -v test_full_pipeline_plots
"""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import pandas as pd


ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "full_pipeline_plots", ROOT / "examples" / "to_counterX" / "plot.py"
)
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)


class CounterfactualPlotTests(unittest.TestCase):
    def test_running_logs_show_budget_settings_without_inventing_results(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, exact in (("at_most", "0"), ("exact", "1")):
                (folder / f"{name}.stats").write_text(
                    f"S NetworkWeights 12\nP global_budgeted_k 3\nP global_budgeted_exact {exact}\n")
            pages = self.capture_report(folder)
        cells = pages[3]["cells"]
        for r, mode in ((1, "at most"), (2, "exactly")):
            self.assertEqual([cells[(r, column)] for column in range(1, 12)],
                             ["12", "3", mode] + ["-"] * 8)

    def test_result_budget_metadata_takes_precedence_over_parameter_fallbacks(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "result.stats"
            path.write_text("S GlobalBudgetedWeightBudget 2\nS GlobalBudgetedBudgetMode exact\n"
                            "P global_budgeted_k 3\nP global_budgeted_exact 0\n")
            stats = plots.read_stats(path)
            self.assertEqual(stats["GlobalBudgetedWeightBudget"], "2")
            self.assertEqual(stats["GlobalBudgetedBudgetMode"], "exact")
            path.write_text("P global_budgeted_k 3\nP global_budgeted_exact invalid\n")
            self.assertNotIn("GlobalBudgetedBudgetMode", plots.read_stats(path))

    def test_skipped_budgeted_method_shows_no_budget_settings(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "skipped.stats"
            path.write_text("P global_budgeted_time_limit 0.0\n"
                            "P global_budgeted_k 3\nP global_budgeted_exact 1\n")
            stats = plots.read_stats(path)
            self.assertNotIn("GlobalBudgetedWeightBudget", stats)
            self.assertNotIn("GlobalBudgetedBudgetMode", stats)
            path.write_text("P global_budgeted_time_limit 20.0\n"
                            "P global_budgeted_k 3\nP global_budgeted_exact 1\n")
            stats = plots.read_stats(path)
            self.assertEqual(stats["GlobalBudgetedWeightBudget"], "3")
            self.assertEqual(stats["GlobalBudgetedBudgetMode"], "exact")

    def test_budgeted_fields_preserve_maximization_units_and_zero_values(self):
        stats = {
            "NetworkWeights": "12", "GlobalBudgetedInputs": "40",
            "GlobalBudgetedWeightBudget": "3", "GlobalBudgetedBudgetMode": "exact",
            "GlobalBudgetedStatus": "Feasible", "GlobalBudgetedFlippedInputs": "0",
            "GlobalBudgetedFlipRate": "0", "GlobalBudgetedChangedWeights": "3",
            "GlobalBudgetedObjectiveBound": "11", "GlobalBudgetedSolverTime": "2.25",
            "GlobalBudgetedRuntime": "2.5", "GlobalMultipleObjectiveBound": "2",
        }
        values = plots.row(stats)
        self.assertEqual(values["Budget budget"], 3)
        self.assertEqual(values["Budget mode"], "exact")
        self.assertEqual(values["Budget status"], "Feasible")
        self.assertEqual(values["Budget inputs"], 40)
        self.assertEqual(values["Budget flipped inputs"], 0)
        self.assertEqual(values["Budget flip rate"], 0)
        self.assertEqual(values["Budget changed weights"], 3)
        self.assertEqual(values["Budget upper bound"], 11)
        self.assertEqual(values["Multi lower bound"], 2)
        self.assertEqual(values["Budget solver time"], 2.25)
        self.assertEqual(values["Budget elapsed time"], 2.5)
        self.assertEqual(plots.cell_value(0, "Budget flipped inputs"), "0")
        self.assertEqual(plots.cell_value(0, "Budget flip rate"), "0.0%")
        self.assertEqual(plots.cell_value(0.125, "Budget flip rate"), "12.5%")
        self.assertEqual(plots.cell_value("at_most", "Budget mode"), "at most")
        self.assertEqual(plots.cell_value("exact", "Budget mode"), "exactly")

    def test_legacy_and_unknown_results_remain_missing_not_zero(self):
        for stats in ({"NetworkWeights": "12", "GlobalMultipleInputs": "40"},
                      {"GlobalBudgetedStatus": "Unknown", "GlobalBudgetedFlippedInputs": "NA",
                       "GlobalBudgetedFlipRate": "NA", "GlobalBudgetedChangedWeights": "NA"}):
            with self.subTest(stats=stats):
                values = plots.row(stats)
                for field in ("flipped inputs", "flip rate", "changed weights"):
                    key = f"Budget {field}"
                    self.assertTrue(pd.isna(values[key]))
                    self.assertEqual(plots.cell_value(values[key], key), "-")
        values = plots.row({"GlobalBudgetedStatus": "Unknown", "GlobalBudgetedObjectiveBound": "40"})
        self.assertEqual(values["Budget status"], "Unknown")
        self.assertEqual(values["Budget upper bound"], 40)
        self.assertIsNone(plots.row({})["Budget status"])
        self.assertIsNone(plots.row({})["Budget mode"])

    def capture_report(self, folder):
        pages = []

        def capture(fig):
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            headings = [text.get_window_extent(renderer) for text in fig.texts[:3]]
            for upper, lower in zip(headings, headings[1:]):
                self.assertGreaterEqual(upper.y0, lower.y1 + 2,
                                        "The title and report notes need visible separation")
            grids = list(fig.axes[0].tables)
            pages.append({
                "title": fig._suptitle.get_text(),
                "notes": [item.get_text() for item in fig.texts],
                "cells": ({position: cell.get_text().get_text()
                           for position, cell in grids[0].get_celld().items()} if grids else {}),
                "empty": [item.get_text() for item in fig.axes[0].texts],
            })

        with patch.object(plots, "PdfPages") as pdf:
            pdf.return_value.__enter__.return_value.savefig.side_effect = capture
            plots.write_report(folder, folder / "preview.pdf")
        return pages

    def test_four_pages_show_budget_mode_flips_upper_bound_and_legacy_rows(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "current.stats").write_text(
                "P global_budgeted_k 3\n"
                "S NetworkWeights 12\nS GlobalBudgetedInputs 40\n"
                "S GlobalBudgetedWeightBudget 3\nS GlobalBudgetedBudgetMode at_most\n"
                "S GlobalBudgetedStatus Feasible\nS GlobalBudgetedFlippedInputs 5\n"
                "S GlobalBudgetedFlipRate 0.125\nS GlobalBudgetedChangedWeights 2\n"
                "S GlobalBudgetedObjectiveBound 11\nS GlobalBudgetedSolverTime 2.25\n"
                "S GlobalBudgetedRuntime 2.5\n"
            )
            (folder / "legacy.stats").write_text(
                "S NetworkWeights 8\nS GlobalMultipleInputs 40\nS GlobalMultipleStatus Optimal\n"
                "S GlobalMultipleChangedWeights 4\nS GlobalMultipleObjectiveBound 4\n"
            )
            pages = self.capture_report(folder)
        self.assertEqual(len(pages), 4)
        self.assertEqual([page["title"] for page in pages], [
            "Individual counterfactual explanations",
            "Global counterfactual explanations (single input)",
            "Global multi-input counterfactual explanations (40 inputs)",
            "Budgeted global counterfactual explanations (40 inputs)",
        ])
        cells = pages[3]["cells"]
        headers = [cells[(0, column)] for column in range(1, 12)]
        self.assertIn("Upper bound\non flips", headers)
        self.assertNotIn("Lower\nbound", headers)
        self.assertEqual([cells[(1, column)] for column in range(1, 12)],
                         ["12", "3", "at most", "40", "Feasible", "5", "12.5%", "2", "11", "2.25", "2.50"])
        self.assertEqual([cells[(2, column)] for column in range(1, 12)], ["8"] + ["-"] * 10)
        self.assertEqual(cells[(1, 0)], "current")
        self.assertEqual(cells[(2, 0)], "legacy")
        self.assertIn("Lower\nbound", pages[2]["cells"].values())
        self.assertTrue(any("maximal only when status is Optimal" in text for text in pages[3]["notes"]))
        self.assertTrue(any("Weight changes are not minimized" in text for text in pages[3]["notes"]))

    def test_titles_give_input_counts_and_rows_give_dataset_sizes(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "small.stats").write_text(
                "C Number of training examples: 70\nC Number of test examples: 30\n"
                "C Number of features: 12\nS NetworkWeights 8\nS IndividualExamples 40\n"
                "S GlobalMultipleInputs 40\n")
            (folder / "large.stats").write_text(
                "C Number of training examples: 700\nC Number of features: 50\n"
                "S NetworkWeights 8\nS IndividualExamples 20\n")
            pages = self.capture_report(folder)
        self.assertEqual([page["title"] for page in pages], [
            "Individual counterfactual explanations (20–40 inputs)",
            "Global counterfactual explanations (single input)",
            "Global multi-input counterfactual explanations (40 inputs)",
            "Budgeted global counterfactual explanations",
        ])
        for page in pages:
            self.assertEqual(page["cells"][(1, 0)], "large")
            self.assertEqual(page["cells"][(2, 0)], "small (100 × 12)")

    def test_individual_page_splits_solved_into_optimal_and_feasible(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "mixed.stats").write_text(
                "S NetworkWeights 8\nS IndividualExamples 40\nS IndividualSolved 30\n"
                "S IndividualOptimal 25\nS IndividualInfeasible 6\nS IndividualUnknown 4\n"
                "S GlobalExamples 40\nS GlobalSolved 40\nS GlobalOptimal 40\n")
            (folder / "legacy.stats").write_text("S NetworkWeights 8\nS IndividualExamples 40\n")
            pages = self.capture_report(folder)
        cells = pages[0]["cells"]
        columns = sorted(c for r, c in cells if r == 0)
        status = {cells[(0, c)]: c for c in columns}
        feasible = status["Feasible\n(not proved\noptimal)"]
        self.assertEqual([cells[(2, c)] for c in range(feasible - 1, feasible + 3)],
                         ["25", "5", "6", "4"])
        for page in pages[:2]:
            self.assertNotIn("Examples", page["cells"].values())
        self.assertEqual(cells[(1, feasible)], "-")
        self.assertNotIn("Feasible\n(not proved\noptimal)", pages[1]["cells"].values())

    def test_titles_split_inputs_by_true_class(self):
        record = '{"rows":[4,7,9,2,5],"classes":[0,0,0,1,1]}'
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "first.stats").write_text(
                "S IndividualClass0Examples 20\nS IndividualClass1Examples 20\n"
                "S IndividualExamples 40\nS GlobalClass0Examples 3\nS GlobalClass1Examples 2\n"
                f"S GlobalMultipleCounterfactual {record}\nS GlobalMultipleInputs 5\n"
                "S GlobalBudgetedCounterfactual NA\nS GlobalBudgetedInputs 5\n")
            (folder / "second.stats").write_text(
                "S IndividualClass0Examples 30\nS IndividualClass1Examples 20\n")
            pages = self.capture_report(folder)
        self.assertEqual([page["title"] for page in pages], [
            "Individual counterfactual explanations (20–30 class 0 + 20 class 1 inputs)",
            "Global counterfactual explanations (single input) (3 class 0 + 2 class 1 inputs)",
            "Global multi-input counterfactual explanations (3 class 0 + 2 class 1 inputs)",
            "Budgeted global counterfactual explanations (5 inputs)",
        ])

    def test_empty_folder_still_has_four_pages(self):
        with TemporaryDirectory() as directory:
            pages = self.capture_report(Path(directory))
        self.assertEqual(len(pages), 4)
        for page in pages:
            self.assertEqual(page["cells"], {})
            self.assertIn("No .stats files found.", page["empty"])

    def test_actual_pdf_is_written_for_legacy_logs(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / "legacy.stats").write_text("S NetworkWeights 8\nS IndividualExamples 40\n")
            self.assertEqual(len(self.capture_report(folder)), 4)
            pdf = folder / "report.pdf"
            plots.write_report(folder, pdf)
            self.assertTrue(pdf.read_bytes().startswith(b"%PDF-"))
            self.assertGreater(pdf.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
