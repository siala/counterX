"""Flip one prediction by changing as few ternary network weights as possible.

Usage:
    from lib.global_counterfactuals_single_input import GlobalCounterfactualsSingleInput

    explainer = GlobalCounterfactualsSingleInput("examples/anneal/anneal.sol", x, verbosity=0)
    result = explainer.solve(time_limit=300)

This implements Section 1 of Paper/paper/paper.tex using DOcplex CP / CP Optimizer.
The solution is nn2 JSON: a .sol path, the JSON data itself, or the trained nn2
network object (e.g. classifier.network_), so nothing has to be written to disk.
Input features and biases stay fixed. Only binary,
single-output threshold networks with integer inputs are supported.
verbosity=1 prints CP Optimizer's search log to standard output during solve;
verbosity=0 (the default) keeps the solver quiet.
"""

from ._counterfactuals_base import _WeightCounterfactualBase


class GlobalCounterfactualsSingleInput(_WeightCounterfactualBase):
    """Construct the weight counterfactual for one feature vector (without its label).

    verbosity=1 prints CP Optimizer's search log during solve (default 0: quiet).
    """

    def __init__(self, solution, X, *, verbosity=0):
        super().__init__(solution, X, verbosity)
        self.original_prediction = self.predict()
        self._build_weight_model([self.X], [self.original_prediction],
                                 name="global_counterfactuals_single_input")
        # Preserve the single-input explainer's layer-by-neuron activation layout.
        self.activations = self.activations[0]

    def predict(self, weights=None):
        """Evaluate this fixed X using Python integer arithmetic and fixed biases."""
        return self._predict(self.X, weights)

    def solve(self, time_limit=300, *, seed=2027, execfile=None):
        """Return status, predictions, changed weights, timing, and a new network JSON.

        Indices in changes are zero-based (layer, source, destination). The time
        limit is solver elapsed time; runtime_seconds measures the whole solve call.
        solver_variables/solver_constraints are CP Optimizer's reported model counts;
        solver_memory_bytes is its MemoryUsage statistic, not Python process memory.
        search_status describes search completion separately from solution status.
        Missing solver statistics remain None.
        Status='Optimal' certifies optimality under CP Optimizer's default tolerances.
        For integer change counts, a tolerance below one implies an exact minimum.
        Infeasible or interrupted searches without a solution return None values.
        """
        solution, result = self._solve(time_limit, seed=seed, execfile=execfile)
        result.update(original_prediction=self.original_prediction,
                      counterfactual_prediction=None, network=None)
        if solution is None:
            return result

        candidate = self._weight_solution(solution)
        prediction = self.predict(candidate["network"]["W"])
        if prediction == self.original_prediction:
            raise AssertionError("Returned network does not flip the original prediction")
        result.update(candidate, counterfactual_prediction=prediction)
        return result
