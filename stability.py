"""Paired weekly block sensitivity of the two leading candidates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from model import predict, split


def compare(history):
    rng = np.random.default_rng(42)
    replicates = []
    for month in (5, 7):
        train, test = split(history, month)
        pair = predict(train, test, ["weighted", "tree"])
        errors = pair.sub(test.posted_rate.to_numpy(), axis=0).abs()
        dates = pd.to_datetime(test.date).reset_index(drop=True)
        block = (dates - dates.min()).dt.days // 7
        delta = errors.weighted - errors.tree
        weeks = delta.groupby(block).agg(["sum", "count"]).to_numpy()
        idx = rng.integers(len(weeks), size=(5000, len(weeks)))
        draws = weeks[idx].sum(axis=1)
        replicates.append(draws[:, 0] / draws[:, 1])
    return np.percentile(np.mean(replicates, axis=0), [2.5, 50, 97.5])


if __name__ == "__main__":
    history = pd.read_csv(Path(sys.argv[1])).sort_values("date", kind="stable")
    print(
        "Weighted minus unweighted dollar MAE, resampled percentiles:",
        compare(history).round(2),
    )
