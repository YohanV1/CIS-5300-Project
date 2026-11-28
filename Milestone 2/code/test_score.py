"""Check our macro F1 against scikit-learn on random predictions.

Usage:
  python code/test_score.py
"""

import random
import sys
import os

from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(__file__))
from score import LABELS, compute_scores  # noqa: E402


def main():
    rng = random.Random(0)
    for trial in range(500):
        n = rng.randint(1, 60)
        gold = [rng.choice(LABELS) for _ in range(n)]
        # sometimes only predict one or two labels, to test the zero-division cases
        choices = rng.sample(LABELS, rng.randint(1, 3))
        pred = [rng.choice(choices) for _ in range(n)]

        ours = compute_scores(gold, pred)
        sk_macro = f1_score(gold, pred, labels=LABELS, average="macro", zero_division=0)
        sk_p, sk_r, sk_f, _ = precision_recall_fscore_support(gold, pred, labels=LABELS, zero_division=0)
        assert abs(ours["macro_f1"] - sk_macro) < 1e-12, (trial, ours["macro_f1"], sk_macro)
        assert abs(ours["accuracy"] - accuracy_score(gold, pred)) < 1e-12
        for i, lab in enumerate(LABELS):
            assert abs(ours["per_label"][lab]["precision"] - sk_p[i]) < 1e-12
            assert abs(ours["per_label"][lab]["recall"] - sk_r[i]) < 1e-12
            assert abs(ours["per_label"][lab]["f1"] - sk_f[i]) < 1e-12
    print("OK: score.py matches scikit-learn on 500 random cases")


if __name__ == "__main__":
    main()
