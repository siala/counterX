python3 -m venv .venv
source .venv/bin/activate
python -m pip install scikit-learn pandas docplex

Solving also requires a CP Optimizer executable discoverable by DOcplex.
Alternatively, pass its path to solve(execfile="/path/to/cpoptimizer").

Dataset notebooks

Each CSV in data/streed has examples/<dataset>/<dataset>.ipynb and its own
<dataset>.key, copied from the Anneal settings. Activate a Python environment with
the notebook dependencies (for example, nn2/.venv), and run the notebook from its
folder or the project root. Set NN2_ROOT if the nn2 checkout is not at ../nn2.
After loading the dataset, each notebook plots the full-dataset class distribution
with the number of examples labeled for every class.
The first run saves that dataset's trained network to <dataset>.sol. Later
runs preserve it unless SAVE_TRAINED_SOLUTION is set to True.
Every notebook evaluates model (weight) and individual counterfactuals only on
the same balanced test evaluation rows.
Both sample 100 examples per true class without replacement (seed 2027). If the
smallest test class has fewer than 100 examples, both sample that smaller count
from every class: min(100, smallest test-class count) examples per class.
Training and predictive-accuracy evaluation still use the full splits. Text
statistics and plots summarize the rows evaluated by each counterfactual method.
The final cell saves the three plots (class distribution and two counterfactual
plots), one per page, to
examples/<dataset>/<dataset>_counterfactual_plots.pdf. Rerunning the cell replaces
that PDF without rerunning the counterfactual evaluations.

Run all dataset notebooks with up to 8 in parallel and save outputs in place:
./examples/run_all_notebooks.sh
Edit the default K in the script or override it, for example:
K=4 ./examples/run_all_notebooks.sh
Use K=1 for sequential execution and --dry-run to list the launch order.
On an error, the script stops launching new notebooks, waits for active ones
to finish, and exits with a nonzero status.
The runner defaults to python from PATH, using the active environment.
Set PYTHON=/path/to/python to override the interpreter, or NN2_ROOT=/path/to/nn2
to override the nn2 checkout location independently.

Command-line experiments

Run one dataset with the active Python environment and CP Optimizer:
python experiments/run_experiment.py anneal

The runner discovers datasets in data/streed and uses a reproducible 20%
stratified test split (split seed 2027). It calls nn2's solve_instance with only
the training and test arrays, leaving every training parameter at its current
NN2 default. It does not read experiments/keys or override solver settings.
Resolved training parameters are recorded in the output.
Model accuracy is evaluated on the full training and test splits.
Both model (weight) and individual counterfactuals use the same test sample:
min(100, smallest test-class count) examples from each class, without replacement.
The counterfactual solver limit defaults to 300 elapsed seconds per example.
Counterfactual inputs and feature domains follow NN2's resolved binary encoding:
with zero_to_minus_one enabled, they use -1/1. This preserves feature-change
counts; reported old/new input values use the encoded coordinates.
Both counterfactual methods use CP Optimizer's default optimality tolerances.
For these datasets and the five-neuron architecture, the tolerances are below
one change, so an Optimal result still certifies the minimum integer change count.
Outer elapsed runtime, including model construction, is reported separately
from solver runtime.

The newly trained network is saved to experiments/solutions/<dataset>.sol.
Use --output-dir to change the solution directory, --nn2-root to select the nn2
checkout, and --test-size to change the held-out fraction. --cf-samples-per-class
and --cf-time-limit affect counterfactual evaluation only. Use --help for the
available options. ./experiments/run.sh launches all 23 datasets in parallel
and saves their logs in experiments/output/.

Output records start with C for comments, P for parameters, and S for statistics,
each followed by a space. Parameter and statistic records contain a name and a
JSON value. This convention applies to every command-line tool here
(run_experiment.py, report_logs.py, run.sh) and is defined in
experiments/records.py. All output, including help, argument errors and Python
warnings, goes to standard output and is flushed as soon as it is written;
nothing is written to standard error. Output from nn2 and other libraries is
forwarded line by line as it happens: its comment lines pass through unchanged
and every other line, including nn2's own P and S records, gains a C prefix.
Statistics include model accuracy and the per-example and aggregate
counterfactual results, including solver runtime, elapsed runtime, solve status,
objective values and solver memory when available.
Each method's summary includes overall and per-class measurement counts, means,
minima, maxima and totals. Missing measurements are null and excluded from means;
optimal_changed_count includes only solver-reported Optimal results. Accuracy values
are fractions from 0 to 1; runtime is in seconds and solver_memory_mib is in MiB.
To retain the output, redirect it to a log, for example:
mkdir -p experiments/output
python experiments/run_experiment.py anneal > experiments/output/anneal.log

Run the experiment-runner checks with:
python -m unittest -v test_experiments

PDF reports from experiment logs

Install the report dependency in your active Python environment:
python -m pip install -r experiments/requirements-reports.txt

Generate one PDF per log in experiments/output/, beside its source log:
python experiments/report_logs.py

Report selected files, a directory, or a quoted glob pattern:
python experiments/report_logs.py experiments/output/audiology.log experiments/output/vote.log
python experiments/report_logs.py 'experiments/output/*.log'

PDFs are saved beside each input log by default. To choose another directory:
python experiments/report_logs.py experiments/output --output-dir reports

The reports use only the logs; they do not train models, run solvers, or require
the original datasets. They include predictive quality, counterfactual outcomes,
optimal change distributions, elapsed runtime distributions, class/correctness
breakdowns, solver memory, frequent changes, and experiment settings. Failed runs
still receive a report with available results and the logged diagnostic.

Counterfactual percentages use recorded cases, with evaluated/planned counts
shown explicitly. Minimum-change statistics use proven-optimal cases; feasible
incumbents are reported separately. Timings include unsuccessful attempts.
Null/nonfinite measurements are excluded, with valid counts retained. Quartiles
and percentiles use linear interpolation. Summary-only logs retain their logged
aggregates but cannot supply quantiles, plots, or per-row comparisons.

Progress, data notes and errors are C lines on standard output.
Malformed records are skipped with a warning. Duplicate row IDs retain the last
record per method. If runs were appended to one file, only the latest run is
reported. Existing PDFs are replaced atomically; distinct inputs sharing a
dataset name receive numbered filenames rather than overwriting one another.
Reports are snapshots: rerun the command after experiments finish. A nonzero
exit code means a report could not be generated, not merely that the recorded
experiment failed. Reports for the remaining readable files are still generated.

Run the report checks with:
python -m unittest -v test_log_reports

Counterfactual library

Each public module names the explanation type first, followed by its variant:

Module                                          Class
lib/individual_counterfactuals.py               IndividualCounterfactuals
lib/global_counterfactuals_single_input.py      GlobalCounterfactualsSingleInput
lib/global_counterfactuals_multiple_inputs.py   GlobalCounterfactualsMultipleInputs
lib/global_counterfactuals_budgeted.py          GlobalCounterfactualsBudgeted

Individual counterfactuals minimize changed input features for one prediction.
The single-input global variant minimizes weight changes for one prediction;
the multiple-input variant minimizes shared weight changes that flip every
supplied prediction; the budgeted variant maximizes flips under a fixed weight
budget. Shared implementation helpers live in lib/_counterfactuals_base.py.

Full counterfactual pipeline

examples/to_counterX/full_pipeline.py trains once and evaluates four
methods on the same balanced sample: individual feature changes, single-input
weight changes, shared weight changes that flip every input, and shared weight
changes that maximize flips under a budget.

Run one dataset from the project root:
.venv/bin/python -B examples/to_counterX/full_pipeline.py --key examples/to_counterX/keys/anneal.key --global-budgeted-k 1

The bundled keys set global_budgeted_k to 1, global_budgeted_exact to false,
and global_budgeted_time_limit to 20 seconds. These are top-level example
settings; they do not change nn2 training parameters. Override them with
--global-budgeted-k, --[no-]global-budgeted-exact, and
--global-budgeted-time-limit. With no setting in a key, the budgeted defaults
are k=2, at most k changes, and 10 solver seconds. A budget larger than the
trained network's weight count is rejected before counterfactual evaluation.

Launch all datasets in the background, forwarding the same overrides to each:
./examples/to_counterX/run.sh --global-budgeted-k 1 --global-budgeted-time-limit 20

Progress goes to examples/to_counterX/run.log and each dataset's records go to
examples/to_counterX/out/<dataset>.stats. GlobalBudgetedCounterfactual records
the sampled rows, predictions, shared edits, flipped_indices within the sample,
and flipped_rows in the original dataset. GlobalBudgetedFlippedInputs is the
achieved flip count, GlobalBudgetedFlipRate is its fraction of sampled inputs,
and GlobalBudgetedObjectiveBound is an upper bound on the maximum flip count.
A zero-flip incumbent is distinct from an interrupted search with no incumbent.

Generate the four-page report (one table per method):
.venv/bin/python -B examples/to_counterX/plot.py

Reports go to examples/to_counterX/PDFs/. The fourth page shows each dataset's
weight budget and mode, achieved flips and percentage, shared changes, upper
bound, status, and timing. Older logs without budgeted results show missing
values; rerun the experiments to obtain measurements for the new method.

Tests:
.venv/bin/python -B -m unittest -v test_full_pipeline test_full_pipeline_plots

Budgeted global counterfactuals (Paper/paper.tex, Section 3)

from lib.global_counterfactuals_budgeted import GlobalCounterfactualsBudgeted

# One modified network is shared by all these fixed input rows.
network = {"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}
X = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
explainer = GlobalCounterfactualsBudgeted(network, X, k=3)
result = explainer.solve(time_limit=300)
print(result["status"], result["flipped_count"])
print(result["flipped_indices"])
print(result["network"])

This maximizes the number of predictions that differ from the original network
while changing at most k weight entries. Use exact=True in the constructor to
require exactly k changes. k must be an integer between zero and the total
number of weight entries. Each changed entry costs one, including originally
zero weights; the inputs, biases, and architecture stay fixed. The first
argument can also be a .sol path or a trained nn2 network object.

X must be a nonempty two-dimensional batch without class labels. Rows retain
their order, and duplicates count separately. flipped_indices are zero-based
row indices; flipped_count is the maximized objective. changed_count and
changes report the actual weight edits. There is no secondary minimization of
weight changes. Both original_predictions and counterfactual_predictions are
returned in input order. Supplied data is not modified.

objective_bound is an upper bound on the maximum flip count. Optimal certifies
the maximum using zero absolute and relative optimality gaps; Feasible gives
an incumbent that may be improved. Without an incumbent, network, changes,
changed_count, counterfactual_predictions, flipped_count, and flipped_indices
are None. A valid zero-flip result returns a network and an empty index list.
Results also include weight_budget, exact_budget, timing, solver statistics,
and search/stop status, as with the other explainers.

Tests:
python -m unittest -v test_global_counterfactuals_budgeted

Individual counterfactuals (Paper/paper.tex, Section 4)

from lib.individual_counterfactuals import IndividualCounterfactuals

# X contains only integer features, without the class label.
# For binary features, explicitly allow 0 and 1 at each coordinate.
explainer = IndividualCounterfactuals(
    "examples/anneal/anneal.sol", X, feature_domains=[{0, 1}] * len(X)
)
result = explainer.solve(time_limit=300)
print(result["status"], result["changed_count"])
print(result["counterfactual_input"])
print(result["changes"])

The saved network remains fixed. Each changed input coordinate costs one.
Supply one finite integer domain per feature, containing its original value:
{X[i]} makes feature i immutable; (0, 2) allows only 0 and 2; range(0, 3)
allows 0, 1, and 2. Unit-step ranges are stored compactly. Continuous values
and fixed-point input_decimals networks are not supported.

Results include original_input, counterfactual_input, both predictions,
changed_count, and changes with zero-based feature indices and old/new values.
They also include the solver version, objective bound, timing, memory, and
search/stop status. Optimal certifies optimality within CP Optimizer's default
tolerances; for integer change counts, a tolerance below one implies an exact minimum.
Feasible returns a valid incumbent without that guarantee. Infeasible means
no flip exists within the supplied domains. An interrupted search with no
solution is not an infeasibility proof. Counterfactual fields are None when
no solution is available.

Single-input weight counterfactuals are available through
lib.global_counterfactuals_single_input.GlobalCounterfactualsSingleInput.

Tests:
python -m unittest -v test_individual_counterfactuals test_global_counterfactuals_single_input test_global_counterfactuals_multiple_inputs test_global_counterfactuals_budgeted
