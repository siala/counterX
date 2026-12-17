"""Maximize simultaneous prediction flips under a shared weight-change budget.

Usage:
    from lib.global_counterfactuals_budgeted import GlobalCounterfactualsBudgeted

    explainer = GlobalCounterfactualsBudgeted(solution, X, k=3)
    result = explainer.solve(time_limit=300)
    modified_network = result["network"]
    flipped_rows = result["flipped_indices"]

This implements Section 3 of Paper/paper/paper.tex using DOcplex CP / CP Optimizer.
The inputs, architecture, and biases stay fixed. All inputs share one set of
weights, each from weight_domain (default (-1, 0, 1)). The objective counts
flipped predictions, not changed weights.
"""

from numbers import Integral

from ._counterfactuals_base import TERNARY_WEIGHTS, _GlobalCounterfactualBase


class GlobalCounterfactualsBudgeted(_GlobalCounterfactualBase):
    """Flip as many fixed input rows as possible by changing at most k weights.

    solution is a .sol path, nn2 JSON data, or a trained nn2 network object.
    X is a nonempty two-dimensional batch of integer features, without labels.
    Rows are copied and kept in order; duplicate rows count separately.
    Both saved activation conventions (-1 or 0) and arbitrary integer class
    labels are respected. Each changed weight costs one, including originally
    zero weights, regardless of its change magnitude or number of affected rows.

    k must be an integer from zero through the number of weight entries.
    Set exact=True to require exactly k changed entries instead of at most k.
    weight_domain lists the integers each weight may take, as for
    GlobalCounterfactualsSingleInput (default (-1, 0, 1)).
    There is no secondary objective minimizing changes among equally good
    networks. Inputs outside X are unconstrained. verbosity=1 prints the solver
    search log; the default verbosity=0 is quiet.
    """

    def __init__(self, solution, X, k, *, exact=False, weight_domain=TERNARY_WEIGHTS,
                 verbosity=0):
        super().__init__(solution, X, weight_domain=weight_domain, verbosity=verbosity)
        weight_count = sum(len(row) for matrix in self.original_weights for row in matrix)
        if isinstance(k, bool) or not isinstance(k, Integral) or not 0 <= k <= weight_count:
            raise ValueError(f"k must be an integer in [0, {weight_count}]")
        if not isinstance(exact, bool):
            raise ValueError("exact must be a Boolean")
        self.k = int(k)
        self.exact = exact

        self._build_weight_constraints(self.X, name="global_counterfactuals_budgeted")
        self.model.add(self.change_count == self.k if exact else self.change_count <= self.k)
        self.flipped = []
        for sample, (activations, prediction) in enumerate(
                zip(self.activations, self.original_predictions)):
            original_bit = int(prediction == self.classes[1])
            flipped = self.model.binary_var(name=f"flipped_{sample}")
            self.model.add(flipped == ((activations[-1][0] == 1) != original_bit))
            self.flipped.append(flipped)
        self.flip_count = self.model.sum(self.flipped)
        self.model.add(self.model.maximize(self.flip_count))
        # An integer objective must be proved exactly, even for large batches.
        self.model.set_parameters(OptimalityTolerance=0, RelativeOptimalityTolerance=0)

    def solve(self, time_limit=300, *, seed=2027, execfile=None):
        """Return the modified network, predictions, flipped rows, and solver status.

        flipped_count is the objective; flipped_indices contains zero-based row
        indices in input order. changed_count and changes describe the actual
        weight modifications, with the same format as GlobalCounterfactualsMultipleInputs.
        weight_budget and exact_budget record the requested budget semantics.
        All returned weight changes, predictions, and the objective are checked
        independently using Python integer arithmetic. Supplied data stays intact.

        objective_bound is an upper bound on the maximum flip count. Optimal
        certifies the maximum with zero absolute and relative optimality gaps.
        Feasible returns an incumbent that may be improved. With no incumbent,
        network, changes, changed_count, counterfactual_predictions, flipped_count,
        and flipped_indices are None; an interrupted search is not an
        infeasibility proof. A zero-flip incumbent returns a network and an empty
        flipped_indices list. Timing and other statistics follow
        GlobalCounterfactualsSingleInput.solve.
        """
        solution, result = self._solve(time_limit, seed=seed, execfile=execfile)
        result.update(original_predictions=list(self.original_predictions),
                      counterfactual_predictions=None, network=None,
                      weight_budget=self.k, exact_budget=self.exact,
                      flipped_count=None, flipped_indices=None)
        if solution is None:
            return result

        candidate = self._weight_solution(solution, check_change_objective=False)
        changed_count = candidate["changed_count"]
        if changed_count > self.k or (self.exact and changed_count != self.k):
            raise AssertionError("Returned network violates the weight-change budget")
        predictions = self.predict(candidate["network"]["W"])
        flipped_indices = [index for index, (old, new) in enumerate(
            zip(self.original_predictions, predictions)) if old != new]
        if len(flipped_indices) != solution.get_objective_values()[0]:
            raise AssertionError("Flipped-input count disagrees with the CP objective")
        result.update(candidate, counterfactual_predictions=predictions,
                      flipped_count=len(flipped_indices), flipped_indices=flipped_indices)
        return result
