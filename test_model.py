"""Run with python -m unittest after placing the organizer inputs per README."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from model import features, predict

DATA = Path(__file__).resolve().parents[1] / "inputs" / "data"


class FreightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_csv(DATA / "train_test.csv", nrows=800)
        cls.future = pd.read_csv(DATA / "validation.csv", nrows=12)

    def test_features_ignore_labels_and_quotes(self):
        altered = self.future.assign(posted_rate=-1, quote_signal=99, load_id="other")
        pd.testing.assert_frame_equal(
            features(self.future, self.history), features(altered, self.history)
        )

    def test_training_only_imputation(self):
        x = self.future.assign(weight=np.nan, market_index=np.nan)
        x.loc[0, "weight"] = -12345
        f = features(x, self.history)
        self.assertEqual(f.weight.iloc[0], 12345)
        self.assertEqual(f.weight.iloc[1], self.history.weight.abs().median())
        self.assertEqual(f.market_index.iloc[0], self.history.market_index.median())

    def test_unseen_city_and_row_order(self):
        x = self.future.assign(pickup="unseen")
        a = predict(self.history, x, ["weighted", "tree", "ridge"])
        b = predict(self.history, x.iloc[::-1], ["weighted", "tree", "ridge"])
        self.assertTrue(np.isfinite(a.to_numpy()).all())
        np.testing.assert_allclose(a, b.iloc[::-1])

    def test_submission(self):
        template = pd.read_csv(DATA / "validation_predictions_template.csv")
        output = pd.read_csv(Path(__file__).with_name("validation_predictions.csv"))
        self.assertEqual(list(output), ["load_id", "predicted_rate"])
        pd.testing.assert_series_equal(output.load_id, template.load_id)
        self.assertTrue(output.load_id.is_unique)
        self.assertTrue(np.isfinite(output.predicted_rate).all())
        self.assertTrue(output.predicted_rate.gt(0).all())
