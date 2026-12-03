python3 -m venv .venv
source .venv/bin/activate
python -m pip install scikit-learn pandas docplex

Solving also requires a CP Optimizer executable discoverable by DOcplex.
Alternatively, pass its path to solve(execfile="/path/to/cpoptimizer").

Dataset notebooks

Each CSV in data/streed has examples/<dataset>/<dataset>.ipynb and its own
example.key, copied from the Anneal settings. Use nn2/.venv (or set NN2_ROOT)
and run the notebook from its folder or the project root.
The first run saves that dataset's trained network to solution.solve. Later
runs preserve it unless SAVE_TRAINED_SOLUTION is set to True.
Every notebook evaluates weight counterfactuals on the full training set and
individual and weight counterfactuals on the same test evaluation rows. When
the test set exceeds 1,000 rows, both use a sample of exactly 1,000, stratified
by true class without replacement (seed 2027); otherwise they use every test row.
Training and predictive-accuracy evaluation still use the full splits. Text
statistics and plots summarize the rows evaluated by each counterfactual method.
The final cell saves the three plots, one per page, to
examples/<dataset>/<dataset>_counterfactual_plots.pdf. Rerunning the cell replaces
that PDF without rerunning the counterfactual evaluations.

Run all dataset notebooks with up to 8 in parallel and save outputs in place:
./examples/run_all_notebooks.sh
Edit the default K in the script or override it, for example:
K=4 ./examples/run_all_notebooks.sh
Use K=1 for sequential execution and --dry-run to list the launch order.
On an error, the script stops launching new notebooks, waits for active ones
to finish, and exits with a nonzero status.
Set PYTHON=/path/to/python or NN2_ROOT=/path/to/nn2 to override the environment.

Individual counterfactuals (paper.tex, Section 2)

from individual_counterfactuals import IndividualCounterfactuals

# X contains only integer features, without the class label.
# For binary features, explicitly allow 0 and 1 at each coordinate.
explainer = IndividualCounterfactuals(
    "examples/anneal/solution.solve", X, feature_domains=[{0, 1}] * len(X)
)
result = explainer.solve(time_limit=10)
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
search/stop status. Optimal certifies the minimum number of changed features;
Feasible returns a valid incumbent without that guarantee. Infeasible means
no flip exists within the supplied domains. An interrupted search with no
solution is not an infeasibility proof. Counterfactual fields are None when
no solution is available.

Weight counterfactuals remain available through counterfactual_explanation.Explainer.

Tests:
python -m unittest -v test_counterfactual_explanation test_individual_counterfactuals
