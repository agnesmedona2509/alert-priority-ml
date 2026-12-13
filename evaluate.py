"""Compare simple ways to predict alert priority on made-up data.
Run: python make_data.py   then   python evaluate.py
"""
import csv

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
LABELS = ["P1", "P2", "P3"]
FEATURES = ["service_tier", "error_rate", "alerts_in_group", "customer_facing",
            "off_hours", "has_runbook"]


def load(path="alerts.csv"):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    x = np.array([[float(r[name]) for name in FEATURES] for r in rows])
    y = np.array([r["priority"] for r in rows])
    return x, y


def rules(x):
    """Hand-written rules, like a person would write them without seeing the data."""
    out = []
    for tier, error, group, customer, _, _ in x:
        if tier == 1 and customer == 1:
            out.append("P1")
        elif tier == 1 or error >= 50:
            out.append("P2")
        else:
            out.append("P3")
    return np.array(out)


def report(name, y_true, y_pred, lines):
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)
    lines.append(f"{name:<25} accuracy {acc:.2f} | P1 precision {prec[0]:.2f} "
                 f"recall {rec[0]:.2f} | macro F1 {f1.mean():.2f}")
    return acc


def main():
    x, y = load()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y)
    lines = []
    lines.append(f"Alerts: {len(y)} made-up | train {len(y_train)} | test {len(y_test)}")
    lines.append("")
    lines.append("1. Results on the test set (alerts the models never saw)")

    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    report("Always the common label", y_test, baseline.predict(x_test), lines)
    report("Hand-written rules", y_test, rules(x_test), lines)

    tree = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(x_train, y_train)
    report("Decision tree (depth 3)", y_test, tree.predict(x_test), lines)

    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    logistic.fit(x_train, y_train)
    pred_log = logistic.predict(x_test)
    report("Logistic regression", y_test, pred_log, lines)

    lines.append("")
    lines.append("2. Logistic regression: confusion matrix (rows = true, columns = predicted)")
    lines.append("        " + "  ".join(f"{p:>4}" for p in LABELS))
    matrix = confusion_matrix(y_test, pred_log, labels=LABELS)
    for label, row in zip(LABELS, matrix):
        lines.append(f"  {label}   " + "  ".join(f"{n:>4}" for n in row))

    lines.append("")
    lines.append("3. Is the test result luck? 5-fold cross-validation, accuracy")
    for name, model in [("Decision tree (depth 3)", DecisionTreeClassifier(max_depth=3, random_state=SEED)),
                        ("Logistic regression", logistic)]:
        scores = cross_val_score(model, x, y, cv=5)
        lines.append(f"{name:<25} mean {scores.mean():.2f} | lowest {scores.min():.2f} | highest {scores.max():.2f}")

    lines.append("")
    lines.append("4. Overfitting check: decision tree depth against accuracy")
    lines.append("depth   train   test")
    for depth in [1, 2, 3, 5, 8, 12]:
        t = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(x_train, y_train)
        lines.append(f"{depth:>5}   {t.score(x_train, y_train):.2f}   {t.score(x_test, y_test):.2f}")

    lines.append("")
    lines.append("5. What the depth-3 tree used (importance, 0 to 1)")
    ranked = sorted(zip(FEATURES, tree.feature_importances_), key=lambda p: -p[1])
    for name, value in ranked:
        lines.append(f"{name:<18} {value:.2f}")

    text = "\n".join(lines)
    print(text)
    with open("results.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()