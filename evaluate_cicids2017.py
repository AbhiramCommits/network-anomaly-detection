"""Evaluate both detectors on the real CICIDS2017 data.

    python evaluate_cicids2017.py

Trains on Monday, which has normal traffic only, and tests on Wednesday, the day
of the DoS attacks. Downloads both files on the first run (400 MB, not committed).
Model settings and the 95% threshold are the ones used on the synthetic data.
"""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from autoencoder import get_reconstruction_errors, train_autoencoder  # noqa: E402
from isolation_forest import train_isolation_forest  # noqa: E402
from preprocess import drop_correlated, drop_low_variance, scale_features  # noqa: E402

SOURCE = "https://huggingface.co/datasets/c01dsnap/CIC-IDS2017/resolve/main/"
FILES = {"monday": "Monday-WorkingHours.pcap_ISCX.csv", "wednesday": "Wednesday-workingHours.pcap_ISCX.csv"}
DATA = ROOT / "data" / "cicids2017"
TRAIN_FLOWS = 100_000
SEED = 42


def load(day):
    path = DATA / FILES[day]
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(SOURCE + FILES[day], partial)
        partial.rename(path)
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    # The port says which service was attacked, not how the traffic behaved.
    frame = frame.drop(columns=["Destination Port", "Fwd Header Length.1"])
    return frame.replace([np.inf, -np.inf], np.nan).dropna().drop_duplicates()


def report(labels, scores, threshold):
    benign = labels == "BENIGN"
    flagged = scores > threshold
    false_alarms = int((flagged & benign).sum())
    found = int((flagged & ~benign).sum())
    rows = {
        "All attacks": {
            "flows": int((~benign).sum()),
            "precision": found / (found + false_alarms),
            "recall": found / int((~benign).sum()),
            "roc_auc": roc_auc_score(~benign, scores),
        }
    }
    for attack in labels[~benign].value_counts().index:
        this = labels == attack
        hits = int((flagged & this).sum())
        rows[attack] = {
            "flows": int(this.sum()),
            "precision": hits / (hits + false_alarms),
            "recall": hits / int(this.sum()),
            "roc_auc": roc_auc_score(this[this | benign], scores[this | benign]),
        }
    return {
        "false_alarm_rate": round(false_alarms / int(benign.sum()), 4),
        "attacks": {k: {m: round(v, 4) for m, v in row.items()} for k, row in rows.items()},
    }


def main():
    torch.manual_seed(SEED)
    monday, wednesday = load("monday"), load("wednesday")
    assert set(monday["Label"]) == {"BENIGN"}
    labels = wednesday.pop("Label").reset_index(drop=True)
    train = monday.drop(columns="Label").sample(TRAIN_FLOWS, random_state=SEED)
    train, _ = drop_low_variance(train)
    train, _ = drop_correlated(train)
    x_train, x_test, _ = scale_features(train, wednesday[train.columns].reset_index(drop=True))
    print(f"{len(x_train)} training flows, {len(x_test)} test flows, {x_train.shape[1]} features")

    forest = train_isolation_forest(x_train, contamination=0.05, random_state=SEED, n_jobs=4)
    network, _ = train_autoencoder(x_train, epochs=50, device="cpu")
    scores = {
        "Isolation Forest": (-forest.decision_function(x_train), -forest.decision_function(x_test)),
        "AutoEncoder": (
            get_reconstruction_errors(network, x_train, device="cpu"),
            get_reconstruction_errors(network, x_test, device="cpu"),
        ),
    }
    results = {
        "training_flows": len(x_train),
        "test_flows": len(x_test),
        "benign_test_flows": int((labels == "BENIGN").sum()),
        "features": x_train.shape[1],
    }
    for name, (on_train, on_test) in scores.items():
        results[name] = report(labels, on_test, np.percentile(on_train, 95))
        print(f"\n{name}: false alarm rate {results[name]['false_alarm_rate']:.1%}")
        print(pd.DataFrame(results[name]["attacks"]).T.to_string())
    (ROOT / "outputs" / "cicids2017_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
