# Balance Scale classifiers

Run all seven classifiers from the project root:

```bash
./examples/1_classifiers/Balance/run.sh
```

The script also works from another working directory. It uses counterX's
`.venv` and the `nn2` checkout at `~/git/nn2`; set `NN2_ROOT` or `PYTHON` to
override those defaults. CP Optimizer must be available for the solver and
iterative runners (counterX's `.venv/bin` is added to `PATH`).

The keys use the existing binarized dataset at
`../data/balance_scale/balance-scale_bin.csv` relative to the project root,
as documented in `data/balance_scale/README.md`. This shared data folder is
outside counterX. If stored elsewhere, update `instance` in the keys.
Each key's path is relative to that key's folder.

The dataset contains 625 rows and 20 binary input columns: five one-hot columns
for each of left load, left distance, right load, and right distance. Its first
column is the class: `0 = Balanced` (49 rows), `1 = Left` (288), `2 = Right`
(288). All three classes and the original class distribution are preserved.
The inputs stay in 0/1 coding.

Like `../old`, every classifier uses seed 2027 and a stratified 70/30 split
(437 training rows, 188 test rows). The keys retain the old small architectures:
solver, iterative, heuristic, MLP, logistic regression, SVM, and decision tree.
The solver has a 30-second limit; the heuristic has one second, and iterative
uses one second for initialization and one second per solver call, one iteration,
and a two-second iteration budget. `heuristic.key` and the iterative initializer use
`heuristic_numeric_3`, the current nn2 default numeric heuristic; the old
`heuristic` runner name is no longer registered.

Each run writes `out_<key name>.log` beside the keys, including training/test
accuracy, per-class results, and confusion matrices. Rerunning replaces these
logs. A failure is reported and the remaining classifiers still run; the script
exits nonzero if any run fails. Extra arguments are forwarded to nn2's
`experiment.py`; options already supplied by a key cannot also be passed on
the command line. No model file is saved by default.

These are quick example settings. Increase the training time limits or adjust
the model sizes in the keys for longer experiments.
