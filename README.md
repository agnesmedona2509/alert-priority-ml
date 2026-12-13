# alert-priority-ml

A practice project: can a simple model predict an alert's priority better than hand-written rules? **All data is made up.** The results show how to evaluate a model. They do not show how well it would work on real alerts.

**How it was built:** step by step: I set up the tools, ran and tested every file in a cloud workspace, and reviewed each result before moving on.

## The data

1,000 made-up alerts with six facts each: service tier (1 to 3), error rate (%), alerts in the group, customer facing (0 or 1), off hours (0 or 1) and has runbook (0 or 1). A hidden score plus random noise decides the priority (P1, P2 or P3): 187 alerts are P1, 394 are P2 and 419 are P3. Off hours and has runbook have no effect on purpose, to check that a model ignores them.

## What is compared

1. **Always the common label:** the baseline. It shows what doing nothing gets.
2. **Hand-written rules:** three lines, written the way a person would without seeing the data.
3. **Decision tree** (depth 3).
4. **Logistic regression.**

20% of the alerts (200) are kept apart as a test set that the models never see. The split uses a fixed seed, so anyone gets the same result.

## Results on the 200 test alerts

| Approach | Accuracy | P1 precision | P1 recall | Macro F1 |
|---|---|---|---|---|
| Always the common label | 0.42 | 0.00 | 0.00 | 0.20 |
| Hand-written rules | 0.55 | 0.62 | 0.62 | 0.56 |
| Decision tree (depth 3) | 0.65 | 0.76 | 0.51 | 0.64 |
| Logistic regression | 0.79 | 0.79 | 0.81 | 0.79 |

- **Is it luck?** 5-fold cross-validation gives a mean accuracy of 0.63 for the tree (0.60 to 0.67) and 0.75 for logistic regression (0.70 to 0.79).
- **Overfitting:** as the tree gets deeper, its accuracy on the training alerts rises from 0.66 (depth 3) to 0.97 (depth 12), but on the test alerts it peaks at 0.72 (depth 5) and falls to 0.67.
- **What the tree used:** customer facing (0.38), service tier (0.34) and alerts in the group (0.26). Off hours and has runbook were ignored (0.00).
- **Logistic regression and P1:** of 37 true P1 alerts it found 30 and labelled 7 as P2. It also labelled 8 P2 alerts as P1.

The full output is in `results.txt`.

## What I take from this

- **A baseline matters.** Always guessing the common label already scores 0.42, so a result has to be read against that.
- **Accuracy hides what matters.** The depth-3 tree scores 0.65 overall, but it finds only about half of the P1 alerts. For urgent alerts, a missed one costs more than a false alarm.
- **Keep test data apart.** A tree that scores 0.97 on its training alerts scores 0.67 on new ones.
- **Why logistic regression wins here.** The made-up priority was built from a weighted sum, which is the kind of pattern logistic regression fits well. Real alerts may not behave like this.
- **A model is a suggestion.** In SignalBridge, a person approves every result. A model like this would only suggest a priority.

## Limits

- The data is made up and small (1,000 alerts). One split was used, with cross-validation as a check.
- The rules are my own three-line guess. Better rules would score higher.
- The tree depth of 3 was chosen before looking at results and was not tuned.
- No real alerts, no deployment. This is not a production system.
- Results may differ slightly with other library versions.

## How to run

You need Python 3 and the two libraries in `requirements.txt`.

- `pip install -r requirements.txt`
- `python make_data.py` makes `alerts.csv`
- `python evaluate.py` prints the report and writes `results.txt`
- `python -m unittest -q` runs the 4 tests

## Files

| File | Purpose |
|---|---|
| `make_data.py` | Makes the made-up alerts |
| `evaluate.py` | Trains and compares the approaches |
| `test_basics.py` | 4 tests: repeatable data, valid labels, the rules, no overlap between train and test |
| `alerts.csv`, `results.txt` | The made-up data and the report I got |
| `requirements.txt` | numpy and scikit-learn |