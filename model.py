"""Forward backtests and final predictions for Spotter's freight loads."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import sparse
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import Ridge


def features(rows, history):
    x = rows.copy()
    for end in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            col = f"{end}_{axis}"
            lookup = history.groupby(end)[col].median()
            x[col] = x[col].fillna(x[end].map(lookup))
    x["weight"] = x.weight.abs().replace(0, np.nan)
    x["weight"] = x.weight.fillna(history.weight.abs().median())
    x["market_index"] = x.market_index.fillna(history.market_index.tail(4500).median())
    date = pd.to_datetime(x.date)
    holidays = USFederalHolidayCalendar().holidays("2024", "2026-02")
    gap = (date.to_numpy()[:, None] - holidays.to_numpy()) / np.timedelta64(1, "D")
    x["holiday"] = np.abs(gap).min(axis=1).clip(max=7)
    x["weekday"] = date.dt.weekday.astype(str)
    x["day"] = date.dt.day
    x["time"] = date.dt.dayofyear
    x["inverse"] = 1 / x.distance
    x["lane"] = x.pickup + "|" + x.delivery
    for axis in ("lat", "lon"):
        x["delta_" + axis] = x["delivery_" + axis] - x["pickup_" + axis]
    return x.drop(columns=["load_id", "date", "posted_rate", "quote_signal", "predicted_rate"],
                  errors="ignore")


def predict(history, future):
    a, b = features(history, history), features(future, history)
    y = (history.posted_rate / history.distance).to_numpy()
    cats = ["pickup", "delivery", "equipment", "weekday", "lane"]
    for col in cats:
        a[col] = a[col].astype("category")
        b[col] = b[col].astype(a[col].dtype)
    tree = lgb.LGBMRegressor(objective="regression_l1", n_estimators=450,
                             learning_rate=.05, n_jobs=6, verbosity=-1,
                             deterministic=True, force_col_wise=True)
    tree.fit(a, y)
    boosted = tree.predict(b)

    # Shrink sparse lane offsets toward additive city effects.
    enc = OneHotEncoder(handle_unknown="ignore")
    scale = StandardScaler()
    nums = a.columns.difference(cats)
    A = sparse.hstack([enc.fit_transform(a[cats]), scale.fit_transform(a[nums])]).tocsr()
    B = sparse.hstack([enc.transform(b[cats]), scale.transform(b[nums])]).tocsr()
    ridge = Ridge(alpha=8, solver="lsqr", tol=1e-6)
    weights = np.ones(len(y))
    for _ in range(6):
        ridge.fit(A, y, sample_weight=weights)
        weights = .25 / np.maximum(.25, abs(y - ridge.predict(A)))
    linear = ridge.predict(B)
    return pd.DataFrame(dict(baseline=np.median(y), tree=boosted, ridge=linear,
                             blend=(linear + boosted) / 2)).mul(future.distance.to_numpy(), axis=0)


def evaluate(d, start, stop):
    train = d[d.date < start]
    test = d[(d.date >= start) & (d.date < stop)]
    err = predict(train, test).sub(test.posted_rate.to_numpy(), axis=0)
    print(start, len(train), len(test), flush=True)
    stats = pd.DataFrame(dict(MAE=err.abs().mean(), RMSE=(err.pow(2).mean())**.5,
                              bias=err.mean()))
    print(stats.round(2), flush=True)
    return stats.MAE


def main(folder):
    d = pd.read_csv(folder / "train_test.csv").sort_values("date", kind="stable")
    print(d.isna().sum(), "nonpositive weights", (d.weight <= 0).sum())
    for month, group in d.groupby(d.date.str[:7]):
        print(month, group.quote_signal.corr(group.posted_rate / group.distance))
    scores = [evaluate(d, "2025-05", "2025-07"), evaluate(d, "2025-07", "2025-09")]
    choice = sum(scores).idxmin()
    print("Selected", choice, flush=True)
    evaluate(d, "2025-09", "2025-11")
    loads = pd.read_csv(folder / "validation.csv")
    chart = pd.read_csv(folder / "december_chart_inputs.csv")
    template = pd.read_csv(folder / "validation_predictions_template.csv")
    if not loads.load_id.is_unique or set(loads.load_id) != set(template.load_id):
        raise ValueError("Validation and template IDs disagree")
    future = pd.concat([loads, chart], ignore_index=True)
    rates = predict(d, future)[choice].round(2).to_numpy()
    template["predicted_rate"] = template.load_id.map(dict(zip(loads.load_id, rates)))
    chart["predicted_rate"] = rates[len(loads):]
    template.to_csv("validation_predictions.csv", index=False)
    chart.to_csv("december_chart_inputs.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
