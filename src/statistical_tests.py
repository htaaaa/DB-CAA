"""Reproduce Table 9 using the published project-level AUC values."""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    tests = []
    for budget in ("n15", "5"):
        rows = read(f"project_auc_{budget}.csv")
        if len({r["project"] for r in rows}) != 19 or len(rows) != 19:
            raise ValueError("Expected one observation per target project")
        db = np.array([float(r["DB-CAA"]) for r in rows])
        for method in rows[0]:
            if method in {"project", "DB-CAA", "Target-LR"}:
                continue
            other = np.array([float(r[method]) for r in rows])
            p = wilcoxon(db, other, alternative="two-sided").pvalue
            cliff = np.sign(db[:, None] - other).mean()
            tests.append((budget, method, p, cliff))
    # Holm step-down adjustment over eight comparisons at each of two budgets.
    expected = {(r["budget"], r["method"]): r for r in read("paired_tests.csv")}
    if len(tests) != 16 or len(expected) != 16:
        raise ValueError("The original comparison family contains 16 tests")
    adjusted = 0.
    print("budget,method,p,holm_p,cliffs_delta")
    for i, (budget, method, p, cliff) in enumerate(sorted(tests, key=lambda t: t[2])):
        adjusted = min(1., max(adjusted, (len(tests) - i) * p))
        row = expected[budget, method]
        np.testing.assert_allclose([p, adjusted, cliff],
            [float(row[k]) for k in ("p", "holm_p", "cliffs_delta")], rtol=0, atol=1e-12)
        print(f"{budget},{method},{p:.12g},{adjusted:.12g},{cliff:.12g}")


if __name__ == "__main__":
    main()
