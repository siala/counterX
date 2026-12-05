"""Flip every supplied prediction with a minimum shared set of weight changes.

Usage:
    from lib.global_counterfactuals import GlobalCounterfactuals

    explainer = GlobalCounterfactuals(solution, [[-1], [1]], verbosity=0)
    result = explainer.solve(time_limit=300)
    modified_network = result["network"]

This implements Section 2 of Paper/paper.tex using DOcplex CP / CP Optimizer.
All input rows, biases, and the architecture stay fixed. A single set of ternary
weights must flip every row's original prediction, and each modified weight
costs one. Inputs outside the supplied batch are unconstrained.
"""

from collections.abc import Mapping

from .counterfactual_explanation import _WeightCounterfactualBase


class _GlobalCounterfactualBase(_WeightCounterfactualBase):
    """Shared validation and prediction for a nonempty batch of fixed inputs."""

    def __init__(self, solution, X, *, verbosity=0):
        super().__init__(solution, X, verbosity)
        self.original_predictions = self.predict()

    def _validated_input(self, X):
        """Copy a nonempty batch and validate every row using the single-input rules."""
        message = "X must be a nonempty two-dimensional sequence of integer feature vectors"
        if isinstance(X, (str, bytes, Mapping)):
            raise ValueError(message)
        try:
            rows = list(X)
        except TypeError as error:
            raise ValueError(message) from error
        if not rows:
            raise ValueError(message)
        inputs = []
        for index, row in enumerate(rows):
            if isinstance(row, (str, bytes, Mapping)):
                raise ValueError(f"X[{index}] must be a one-dimensional integer feature vector")
            try:
                inputs.append(super()._validated_input(row))
            except ValueError as error:
                raise ValueError(f"Invalid input row X[{index}]: {error}") from error
        return inputs

    def predict(self, weights=None):
        """Evaluate every fixed row with Python integers, returning labels in input order."""
        return [self._predict(x, weights) for x in self.X]


class GlobalCounterfactuals(_GlobalCounterfactualBase):
    """Find one weight counterfactual for a nonempty batch of fixed inputs.

    solution is a .sol path, nn2 JSON data, or a trained nn2 network object.
    X contains integer feature vectors without class labels; even a singleton
    batch must be two-dimensional, e.g. [[1, 0]]. Rows are copied, their order
    is preserved, and duplicates are allowed.

    Both saved activation conventions (low_activation=-1 or 0) and arbitrary
    pairs of integer class labels are respected. Weights and change indicators
    are shared across inputs; activations are indexed by input, layer, neuron.
    verbosity=1 prints CP Optimizer's search log during solve (default 0: quiet).
    """

    def __init__(self, solution, X, *, verbosity=0):
        super().__init__(solution, X, verbosity=verbosity)
        self._build_weight_model(self.X, self.original_predictions,
                                 name="global_counterfactuals")

    def solve(self, time_limit=300, *, seed=2027, execfile=None):
        """Return one modified network and predictions for every supplied input.

        original_predictions and counterfactual_predictions are lists in input
        order. changes contains each modified weight once, with zero-based
        layer/source/destination indices and old/new values. The saved network
        and supplied data are never modified. Returned weights and all prediction
        flips are independently checked using Python integer arithmetic.

        Timing, bounds, solver statistics, search/stop status, and optimality
        follow Explainer.solve. A feasible incumbent is returned even if
        optimality is unproved. Infeasible or interrupted searches with no
        solution return None for network, counterfactual_predictions, changes,
        and changed_count. Separate flips may exist without a shared solution.
        """
        solution, result = self._solve(time_limit, seed=seed, execfile=execfile)
        result.update(original_predictions=list(self.original_predictions),
                      counterfactual_predictions=None, network=None)
        if solution is None:
            return result

        candidate = self._weight_solution(solution)
        predictions = self.predict(candidate["network"]["W"])
        if any(new == old for new, old in zip(predictions, self.original_predictions)):
            raise AssertionError("Returned network does not flip every original prediction")
        result.update(candidate, counterfactual_predictions=predictions)
        return result
