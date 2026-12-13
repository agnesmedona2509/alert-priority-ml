"""Make a file of made-up alerts. All data is invented. Run: python make_data.py"""
import csv
import random

SEED = 42
ROWS = 1000
FIELDS = ["service_tier", "error_rate", "alerts_in_group", "customer_facing",
          "off_hours", "has_runbook", "priority"]


def make_rows(seed=SEED, rows=ROWS):
    rng = random.Random(seed)
    tier_points = {1: 2.0, 2: 1.0, 3: 0.0}
    data = []
    for _ in range(rows):
        tier = rng.choice([1, 2, 3])
        error_rate = rng.randint(0, 100)
        group = rng.randint(1, 12)
        customer = rng.choice([0, 1])
        off_hours = rng.choice([0, 1])
        runbook = rng.choice([0, 1])
        # A hidden score decides the priority. Off hours and runbook do not
        # matter on purpose, so we can check that a model ignores them.
        score = (tier_points[tier] + error_rate / 50 + group / 6
                 + 1.5 * customer + rng.gauss(0, 0.8))
        if score >= 5.4:
            priority = "P1"
        elif score >= 3.6:
            priority = "P2"
        else:
            priority = "P3"
        data.append([tier, error_rate, group, customer, off_hours, runbook, priority])
    return data


if __name__ == "__main__":
    data = make_rows()
    with open("alerts.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(data)
    counts = {p: sum(1 for r in data if r[-1] == p) for p in ("P1", "P2", "P3")}
    print("Wrote alerts.csv with", len(data), "made-up alerts:", counts)