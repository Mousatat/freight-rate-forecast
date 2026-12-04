"""Protocol tests that run without the private assessment files."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model import metrics, select, split, submit, validate


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        df = pd.DataFrame(
            dict(
                load_id=["a", "b", "c"],
                distance=[100, 200, 300],
                date=["2025-01-01", "2025-11-01", "2025-11-02"],
                pickup="A",
                delivery="B",
                pickup_lat=42,
                pickup_lon=-80,
                delivery_lat=37,
                delivery_lon=-85,
                equipment="Dry Van",
                weight=32000,
                market_index=1.1,
            )
        )
        self.d = df.iloc[:1].assign(posted_rate=200)
        self.loads = df.iloc[1:]
        self.template = pd.DataFrame(dict(load_id=["c", "b"], predicted_rate=np.nan))
        self.chart = (
            df.iloc[:1]
            .assign(date="2025-12-01")
            .drop(columns=["load_id", "market_index"])
        )

    def test_forward_boundaries(self):
        dates = pd.DataFrame(
            dict(date=["2025-04-30", "2025-05-01", "2025-06-30", "2025-07-01"])
        )
        a, b = split(dates, 5)
        self.assertEqual(list(a.index), [0])
        self.assertEqual(list(b.index), [1, 2])

    def test_diagnostics_cannot_choose_winner(self):
        scores = pd.DataFrame(
            dict(
                model=["tree"] * 3 + ["ridge"] * 3 + ["with_quote"] * 3,
                start=[5, 7, 9] * 3,
                mae=[1, 2, 1000, 2, 3, 0, 0, 0, 0],
            )
        )
        self.assertEqual(select(scores), "tree")

    def test_reordered_template(self):
        with tempfile.TemporaryDirectory() as folder:
            validate(self.d, self.loads, self.template, self.chart)
            submit(
                self.d, self.loads, self.template, self.chart, "baseline", Path(folder)
            )
            pred = pd.read_csv(Path(folder) / "validation_predictions.csv")
            self.assertEqual(list(pred.predicted_rate), [600, 400])

    def test_bad_inputs(self):
        for bad in [
            self.loads.assign(distance=0),
            self.loads.assign(load_id="b"),
            self.loads.assign(date="2025-01-01"),
            self.loads.assign(posted_rate=1),
        ]:
            with self.assertRaises(ValueError):
                validate(self.d, bad, self.template, self.chart)

    def test_dollar_metrics(self):
        result = metrics(np.array([-3.0, 1.0]))
        self.assertEqual(result["mae"], 2)
        self.assertEqual(result["bias"], -1)
