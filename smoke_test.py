#!/usr/bin/env python3
"""Pipeline smoke test using SYNTHETIC URLs only; never report these as research results."""
import random
import string
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


def word(rng, length):
    return "".join(rng.choices(string.ascii_lowercase, k=length))


def make_legitimate(rng, index):
    return f"https://www{index}.{word(rng, 8)}.com/{word(rng, 5)}"


def make_phishing(rng, index):
    tld = rng.choice(["xyz", "top", "com"])
    return f"http://{word(rng, 6)}-{index}-secure-login.{tld}/verify?id={rng.randint(1, 999)}"


def main():
    rng = random.Random(0)
    project_dir = Path(__file__).resolve().parent
    experiment_script = project_dir / "run_experiments.py"
    if not experiment_script.exists():
        raise FileNotFoundError(
            f"Could not find {experiment_script}. Keep smoke_test.py beside run_experiments.py."
        )

    with tempfile.TemporaryDirectory(prefix="phishing_smoke_test_") as tmp_dir:
        tmp = Path(tmp_dir)
        phi_rows = (
            [(make_legitimate(rng, i), 1) for i in range(600)]
            + [(make_phishing(rng, i), 0) for i in range(400)]
        )
        han_rows = (
            [(make_legitimate(rng, 10000 + i), "legitimate") for i in range(300)]
            + [(make_phishing(rng, 10000 + i), "phishing") for i in range(300)]
        )
        pd.DataFrame(phi_rows, columns=["URL", "label"]).to_csv(tmp / "phi.csv", index=False)
        pd.DataFrame(han_rows, columns=["url", "status"]).to_csv(tmp / "han.csv", index=False)

        subprocess.run(
            [
                sys.executable, str(experiment_script),
                "--phiusiil", str(tmp / "phi.csv"),
                "--hannousse", str(tmp / "han.csv"),
                "--out", str(tmp / "out"),
                "--seeds", "1", "--folds", "5", "--train-cap", "1000",
                "--models", "logreg,rf,hgb",
            ],
            check=True,
        )

        required = [
            "dataset_report.json", "results_raw.csv",
            "results_summary.csv", "feature_shift_ks.csv",
        ]
        for filename in required:
            if not (tmp / "out" / filename).is_file():
                raise AssertionError(f"Expected output was not created: {filename}")

    print("SMOKE TEST PASSED (synthetic data only; not research evidence).")


if __name__ == "__main__":
    main()
