counterX computes counterfactual explanations for binary neural networks trained
with nn2, using IBM CP Optimizer through DOcplex.

Setup

python3 -m venv .venv
source .venv/bin/activate
python -m pip install scikit-learn pandas docplex matplotlib

Solving also requires a CP Optimizer executable. The pipeline scripts use the
cpoptimizer in .venv/bin when it is there; otherwise DOcplex looks for one on
PATH. Library users can also pass solve(execfile="/path/to/cpoptimizer").

Training uses nn2 in place from its own checkout, ~/git/nn2 by default; set
NN2_ROOT to use another location. nn2 is not copied into counterX. Run
everything with counterX's .venv: if your shell activates another virtualenv
(such as nn2's), call .venv/bin/python explicitly, as the commands below do.
The counterfactual library itself (lib/) needs only DOcplex, not nn2.

Training classifiers with nn2

examples/1_classifiers/Balance/run.sh trains seven classifiers on the binarized
Balance Scale dataset with nn2's lib/experiment.py, one after another. The
dataset is ../data/balance_scale/balance-scale_bin.csv, in the shared data
folder outside counterX: 625 rows, 20 one-hot binary features, and three classes
(Balanced, Left, Right). Every key uses seed 2027 and a stratified 70/30 split.
See examples/1_classifiers/Balance/README.md for the keys and dataset layout.
The previous anneal examples are archived in examples/1_classifiers/old/.

Each log goes to out_<key name>.log beside the keys. The script drops other
virtualenvs from PATH and uses counterX's .venv; set PYTHON to override the
interpreter. Extra options are forwarded to experiment.py. No key sets nn2's
"solution" option, so no network file is written.
./examples/1_classifiers/Balance/run.sh

Car Evaluation notebook

Notebooks/car_evaluation_onehot_multiclass.ipynb follows the Balance Scale
example with four car-acceptability classes. It reads data/car_evaluation/car.data
and encodes the six original attributes into 21 one-hot columns inside the
notebook. Run it with counterX's .venv and the usual NN2_ROOT checkout.
The original UCI files and download details are in data/car_evaluation/.

The notebook trains one network, plots overall and per-class accuracy, and
targets exactly the Acceptable class on five held-out examples per true class.
Buying and maintenance price categories cannot increase, passenger capacity
stays fixed, and safety cannot decrease. Changes count original attributes.
An exhaustive check over all 1,728 profiles verifies the counterfactual results.

Full counterfactual pipeline

examples/to_counterX/full_pipeline.py trains one network with nn2 from a key,
then explains it on a balanced sample of the full dataset (training plus test
rows): 20 examples per true class by default (--examples-per-class), drawn with
the run's seed. The run stops before training if a class has too few examples.
Four methods use the same sample:
  individual       fewest changed input features that flip each prediction
  global           fewest changed weights that flip each prediction separately
  global_multiple  fewest shared weight changes that flip every prediction at once
  global_budgeted  most flipped predictions with at most k (or exactly k)
                   shared weight changes

--key is required and has no default. The dataset and the seed come from
--instance and --seed, or else from the key's "instance" and "seed"; nn2 rejects
a value given both ways. examples/to_counterX/keys/ holds the settings shared by
every dataset, in one key, default.key, with neither field, and
examples/to_counterX/instances.txt lists the datasets of data/streed-cleaned,
where each two-valued attribute is one column (see its README.txt). Run one
dataset from the project root:
.venv/bin/python -B examples/to_counterX/full_pipeline.py --key examples/to_counterX/keys/default.key --instance data/streed-cleaned/anneal.csv --seed 2027
--instance is relative to the current folder. The seed drives the train/test
split, training, the sampled examples and the counterfactual solvers.

Nothing is written to a solution file by default: the trained network stays an
in-memory object (classifier.network_) and is passed directly to the explainers.
--solution PATH is an option, only for when you want the network saved as nn2
JSON; none of the bundled scripts use it.

default.key trains with nn2's solver runner (timelimit_solver 120 seconds,
binary weights, 30% test split) and sets these top-level example settings,
which are read by the pipeline, not by nn2:
  individual_time_limit       5      solver seconds per example
  global_time_limit           5      solver seconds per example
  global_multiple_time_limit  5      solver seconds for the one shared solve
  global_budgeted_time_limit  5      solver seconds for the one budgeted solve
  global_budgeted_k           1      weight-change budget k
  global_budgeted_exact       false  at most k changes (true: exactly k)
  verbosity                   0      1 prints each example's result as a C line
A key without them gets 3, 3, 10 and 10 seconds, k=2, at most k, and verbosity
0. Each setting has a command-line option of the same name that overrides the
key, for example --global-budgeted-k 3 or --global-budgeted-exact. A budget
larger than the network's weight count is rejected before any counterfactual is
computed. The solver's own verbosity stays in the key's "parameters".

A time limit of 0 skips that method: it is not solved, and the output has only
its P record (showing 0.0) and a "C Skipping ..." comment, no S records, so its
page in the report shows "-". For example, to run only the budgeted method:
--individual-time-limit 0 --global-time-limit 0 --global-multiple-time-limit 0
When the budgeted method is skipped, its k is not checked against the network.

nn2 recodes binary features from 0/1 to -1/1 before training (its
zero_to_minus_one option, on by default), so the explainers work on the recoded
inputs. In an individual counterfactual a binary feature may take either value,
any other feature may take any value observed in the dataset, and each changed
feature counts one. Individual changes are reported in dataset values (0/1).

Each solve ends with one status: Optimal (the change count is proved minimal,
or the flip count maximal), Feasible (a result was found but not proved
optimal), Infeasible (proved that no counterfactual exists) or Unknown (no
result and no proof, for example when the time limit ran out). Training is also
time-limited, so the trained network can differ between runs, and a short limit
can return a network that predicts the same class for every input. All its
individual counterfactuals are then Infeasible: when a whole dataset is
Infeasible, check its FinalTrainConfusion record.

Output records start with C (comment), P (parameter) or S (statistic); P and S
records carry a name and a JSON value. nn2's lib/output.py defines the format.
Individual* and Global* statistics cover all sampled examples, and
IndividualClass<c>* and GlobalClass<c>* each true class: the numbers of
Examples, Solved, Optimal, Infeasible and Unknown, plus change counts and solver
times. GlobalMultiple* and GlobalBudgeted* each describe one shared solve.
GlobalBudgetedCounterfactual lists the sampled rows, predictions, shared weight
changes, flipped_indices within the sample and flipped_rows in the original
dataset. GlobalBudgetedFlippedInputs is the achieved flip count,
GlobalBudgetedFlipRate its fraction of the sample, and
GlobalBudgetedObjectiveBound an upper bound on the maximum flip count.
NetworkWeights counts weight entries, including zeros and excluding biases.

Run every key on every dataset with every seed, 8 runs at a time, in the
background:
./examples/to_counterX/run.sh

Its defaults are set at the top of the script, and each has an option that
overrides it:
  keys=keys                --keys DIR         folder of shared keys (*.key)
  instances=instances.txt  --instances FILE   one dataset path per line
  seed_start=2027          --seed-start N     the first seed
  seeds=1                  --seeds N          seeds seed_start .. seed_start+N-1
Paths set at the top are relative to the script's folder, and paths given as
options to the current folder. Datasets in the instances file are relative to
that file's folder, and blank lines and lines starting with # are skipped. A
key must not set "instance" or "seed". Every other option is forwarded to each
run, for example:
./examples/to_counterX/run.sh --seeds 5 --global-budgeted-k 3 --global-budgeted-time-limit 30

The keys folder, the instances file (including every dataset it lists) and the
seeds are checked before anything runs. The terminal returns at once, closing it
does not stop the run, and the script prints the command that does. Progress
goes to examples/to_counterX/run.log and each run's records go to
examples/to_counterX/out/<dataset>.<key>.seed<seed>.stats; a failed run is
recorded there and in run.log, and the others still run. run.sh always uses
counterX's .venv. Edit k in the script to change how many run at once.

Generate the report from out/, or from another folder of .stats files:
.venv/bin/python -B examples/to_counterX/plot.py [folder]

It writes examples/to_counterX/PDFs/results_<month>_<day>_<hour>_<minute>_<second>.pdf
and opens it in Adobe Acrobat, or else the default PDF viewer. Each page has one
row per .stats file, that is per run (dataset, key and seed), labelled with its
file name:
  1 individual: mean solver time and mean changed features, overall and per
    true class, and the numbers of Optimal, Feasible, Infeasible and Unknown
    inputs
  2 global (single input): the same for changed weights, without Feasible
  3 global multi-input: status, shared changed weights, lower bound and timing
  4 budgeted global: weight budget and mode, achieved flips and their
    percentage, shared changed weights, upper bound on flips, status and timing
Every page shows the network's weight count, and each dataset label gives its
size (instances x features). Missing or unreported values are shown as "-".

Tests:
.venv/bin/python -B -m unittest -v test_full_pipeline test_full_pipeline_plots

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

The network's weights may be any integers, and its biases always stay fixed.
The three global variants choose each weight from weight_domain, which must
contain every original weight. nn2 does not save the domain it trained with,
so the default is ternary, (-1, 0, 1). Pass nn2's domain to match training:
(-1, 1) for binary_weights=1, range(-R, R + 1) for weight_bound=R, and
[w for w in range(-R, R + 1) if w] for both, e.g.
GlobalCounterfactualsSingleInput(network, x, weight_domain=(-1, 1)).
Every class takes the network as an object: a trained nn2 network
(classifier.network_) or its JSON data as a dict, as in the examples below.
A .sol path is accepted too, but nothing requires a file, and the explainers
never write one. Import the classes from the project root. counterX's lib shares its package
name with nn2's lib, which is how full_pipeline.py uses both.

Budgeted global counterfactuals (Paper/paper/paper.tex, Section 3)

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
argument can also be a trained nn2 network object, or optionally a .sol path.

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

Individual counterfactuals (Paper/paper/paper.tex, Section 4)

from lib.individual_counterfactuals import IndividualCounterfactuals

# The network is an in-memory object: here its nn2 JSON data as a dict; a
# trained nn2 network (classifier.network_) works the same way.
network = {"W": [[[1], [1], [1]]], "b": [[0]], "low_activation": -1}
# X contains only integer features, without the class label, in the coding the
# network was trained on: nn2 recodes binary features to -1/1 by default, so
# allow both values at each binary coordinate ({0, 1} if zero_to_minus_one=0).
X = [1, -1, -1]
explainer = IndividualCounterfactuals(network, X, feature_domains=[{-1, 1}] * len(X))
result = explainer.solve(time_limit=300)
print(result["status"], result["changed_count"])
print(result["counterfactual_input"])
print(result["changes"])

This prints Optimal 1: changing feature 2 from -1 to 1 flips the prediction.
The network remains fixed. Each changed input coordinate costs one.
Supply one finite integer domain per feature, containing its original value:
{X[i]} makes feature i immutable; (0, 2) allows only 0 and 2; range(0, 3)
allows 0, 1, and 2. Unit-step ranges are stored compactly. Continuous values
and fixed-point input_decimals networks are not supported.

The threshold output head accepts both nn2's current "exact" name and the legacy
"threshold" name. The supplied network and its head metadata are preserved.

Set target_class to a class label to request that prediction instead of any
flip. If the input already has the target prediction, zero changes are optimal.
Omitting target_class keeps the original prediction-flip behavior. With a
multiclass network, both modes require the counterfactual to single out its
class: only its output fires (with the max head, its score is strictly the
largest). A tie, or no output firing, does not count, even though nn2's predict
then returns the first tied class or the first class.

Results include original_input, counterfactual_input, both predictions,
changed_count, and changes with zero-based feature indices and old/new values.
They also include the solver version, objective bound, timing, memory, and
search/stop status. Optimal certifies optimality within CP Optimizer's default
tolerances; for integer change counts, a tolerance below one implies an exact minimum.
Feasible returns a valid incumbent without that guarantee. Infeasible means
no flip (or requested target) exists within the supplied domains. An interrupted search with no
solution is not an infeasibility proof. Counterfactual fields are None when
no solution is available.

Single-input weight counterfactuals are available through
lib.global_counterfactuals_single_input.GlobalCounterfactualsSingleInput.

Tests:
.venv/bin/python -B -m unittest -v test_individual_counterfactuals test_global_counterfactuals_single_input test_global_counterfactuals_multiple_inputs test_global_counterfactuals_budgeted
