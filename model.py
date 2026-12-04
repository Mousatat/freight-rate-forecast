"""Forward backtests and final predictions for Spotter's freight loads."""

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler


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
    return x.drop(
        columns=["load_id", "date", "posted_rate", "quote_signal", "predicted_rate"],
        errors="ignore",
    )


def prepare(history, future):
    a, b = features(history, history), features(future, history)
    cats = ["pickup", "delivery", "equipment", "weekday", "lane"]
    for col in cats:
        a[col] = a[col].astype("category")
        b[col] = b[col].astype(a[col].dtype)
    return a, b[a.columns], cats


def robust_ridge(a, b, cats, y, anchored=False):
    """Iterative Huber weights reduce the influence of extreme posted prices."""
    a, b, cats = a.copy(), b.copy(), cats.copy()
    if anchored:
        # Replace extrapolating trend and index with regularized week effects.
        # Carry the last observed week into the forecast period.
        a["week"] = ((a.time - 1) // 7).astype(str)
        b["week"] = str((a.time.max() - 1) // 7)
        cats.append("week")
        for x in (a, b):
            x.drop(columns=["time", "market_index"], inplace=True)
    enc = OneHotEncoder(handle_unknown="ignore")
    scale = StandardScaler()
    nums = a.columns.difference(cats)
    A = sparse.hstack(
        [enc.fit_transform(a[cats]), scale.fit_transform(a[nums])]
    ).tocsr()
    B = sparse.hstack([enc.transform(b[cats]), scale.transform(b[nums])]).tocsr()
    ridge = Ridge(alpha=8, solver="lsqr", tol=1e-6)
    weights = np.ones(len(y))
    for _ in range(6):
        ridge.fit(A, y, sample_weight=weights)
        weights = 0.25 / np.maximum(0.25, abs(y - ridge.predict(A)))
    return ridge.predict(B)


BLENDS = {"blend": ("tree", "ridge"), "anchored_blend": ("tree", "anchored")}
CANDIDATES = [
    "baseline",
    "tree",
    "direct",
    "weighted",
    "no_market",
    "ridge",
    "anchored",
    "catboost",
    *BLENDS,
]
# Quote is unavailable for the chart and unstable in development.
# Its inclusion is a controlled diagnostic, excluded from selection.
EXPERIMENTS = CANDIDATES + ["with_quote", "weight_missing"]


def predict(history, future, names=("tree", "ridge", "blend")):
    a, b, cats = prepare(history, future)
    distance = future.distance.to_numpy()
    y = (history.posted_rate / history.distance).to_numpy()
    cache = {}

    def fit(name):
        if name in cache:
            return cache[name]
        if name in BLENDS:
            rate = np.mean([fit(n) for n in BLENDS[name]], axis=0)
        elif name == "baseline":
            rate = np.median(y) * distance
        elif name in ("ridge", "anchored"):
            rate = robust_ridge(a, b, cats, y, name == "anchored") * distance
        elif name == "catboost":
            from catboost import CatBoostRegressor

            def strings(x):
                return x.assign(
                    **{
                        k: x[k].astype("string").fillna("unknown").astype(str)
                        for k in cats
                    }
                )

            model = CatBoostRegressor(
                loss_function="MAE",
                iterations=600,
                depth=6,
                learning_rate=0.08,
                thread_count=6,
                random_seed=42,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(strings(a), y, cat_features=cats)
            rate = model.predict(strings(b)) * distance
        else:
            if name not in EXPERIMENTS:
                raise ValueError(name)
            train, test = a.copy(), b.copy()
            if name == "no_market":
                train.pop("market_index")
                test.pop("market_index")
            if name == "with_quote":
                train["quote_signal"] = history.quote_signal
                test["quote_signal"] = future.quote_signal
            if name == "weight_missing":
                median = history.weight[history.weight > 0].median()
                for x, raw in ((train, history), (test, future)):
                    x["weight"] = raw.weight.where(raw.weight > 0, median)
            model = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=450,
                learning_rate=0.05,
                n_jobs=6,
                verbosity=-1,
                deterministic=True,
                force_col_wise=True,
            )
            target = history.posted_rate if name == "direct" else y
            w = (
                history.distance / history.distance.mean()
                if name == "weighted"
                else None
            )
            model.fit(train, target, sample_weight=w)
            rate = model.predict(test)
            if name != "direct":
                rate *= distance
        cache[name] = rate
        return rate

    return pd.DataFrame({name: fit(name) for name in names})


def split(d, month):
    start = pd.Timestamp(2025, month, 1)
    dates = pd.to_datetime(d.date)
    return d[dates < start], d[
        (dates >= start) & (dates < start + pd.DateOffset(months=2))
    ]


def metrics(err):
    square = err**2
    return dict(
        n=len(err),
        mae=np.abs(err).mean(),
        rmse=np.sqrt(square.mean()),
        bias=err.mean(),
        median_error=np.median(err),
        medae=np.median(np.abs(err)),
        tail_share=np.sort(square)[-max(1, round(len(err) * 0.01)) :].sum()
        / square.sum(),
    )


def backtest(d, out):
    records, segments = [], []
    for month in (5, 7, 9, 6, 8):
        train, test = split(d, month)
        estimates = predict(train, test, EXPERIMENTS)
        bands = pd.cut(
            test.distance, [0, 500, 1500, np.inf], labels=["short", "medium", "long"]
        )
        for name in estimates:
            error = estimates[name].to_numpy() - test.posted_rate.to_numpy()
            row = dict(start=month, model=name, train_n=len(train))
            records.append(dict(**row, **metrics(error)))
            for field, groups in (
                ("miles", bands),
                ("equipment", test.equipment),
                ("month", test.date.str[:7]),
            ):
                for group in groups.unique():
                    segments.append(
                        dict(
                            **row,
                            field=field,
                            group=group,
                            **metrics(error[groups == group]),
                        )
                    )
        print(
            month,
            estimates.sub(test.posted_rate.to_numpy(), axis=0).abs().mean(),
            flush=True,
        )
    scores = pd.DataFrame(records)
    scores.to_csv(out / "windows.csv", index=False, float_format="%.6f")
    pd.DataFrame(segments).to_csv(
        out / "segments.csv", index=False, float_format="%.6f"
    )
    return select(scores)


def select(scores):
    eligible = scores[scores.start.isin([5, 7]) & scores.model.isin(CANDIDATES)]
    return eligible.groupby("model").mae.mean().idxmin()


def city_stress(d, winner, out):
    """Paired diagnostic on identical loads, with four cities removed from training."""
    train, test = split(d, 9)
    cities = sorted(set(train.pickup) | set(train.delivery))
    omitted = set(np.random.default_rng(42).choice(cities, 4, replace=False))

    def involves(x):
        return x.pickup.isin(omitted) | x.delivery.isin(omitted)

    test = test[involves(test)]
    rows = []
    for scenario, h in [("known", train), ("withheld", train[~involves(train)])]:
        pred = predict(h, test, [winner])[winner].to_numpy()
        rows.append(
            dict(
                scenario=scenario,
                cities="|".join(sorted(omitted)),
                train_n=len(h),
                **metrics(pred - test.posted_rate.to_numpy()),
            )
        )
    pd.DataFrame(rows).to_csv(out / "city_stress.csv", index=False, float_format="%.6f")


def positive(values):
    return np.isfinite(values).all() and (values > 0).all()


def validate(d, loads, template, chart):
    for frame in (d, loads, template):
        if frame.load_id.isna().any() or not frame.load_id.is_unique:
            raise ValueError("Missing or repeated load ID")
    if set(loads.load_id) != set(template.load_id) or set(loads.load_id) & set(
        d.load_id
    ):
        raise ValueError("Mismatched or overlapping load IDs")
    if list(template.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Unexpected template schema")
    for frame in (d, loads, chart):
        if not positive(frame.distance) or pd.to_datetime(frame.date).isna().any():
            raise ValueError("Invalid distance or date")
    if not positive(d.posted_rate) or "posted_rate" in loads:
        raise ValueError("Invalid labeled/unlabeled partition")
    if pd.to_datetime(d.date).max() >= pd.to_datetime(loads.date).min():
        raise ValueError("Forecast period overlaps training")


def submit(d, loads, template, chart, winner, out):
    future = pd.concat([loads, chart], ignore_index=True)
    rates = predict(d, future, [winner])[winner].round(2).to_numpy()
    if not positive(rates):
        raise ValueError("Invalid predicted rates")
    by_id = pd.Series(rates[: len(loads)], index=loads.load_id)
    template = template.assign(predicted_rate=template.load_id.map(by_id))
    chart = chart.assign(predicted_rate=rates[len(loads) :])
    template.to_csv(
        out / "validation_predictions.csv", index=False, float_format="%.2f"
    )
    chart.to_csv(out / "december_chart_inputs.csv", index=False)


def main():
    import argparse

    from explore import audit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Refit winner from checked-in scores without rerunning experiments",
    )
    args = parser.parse_args()

    def read(name):
        path = args.folder / (name + ".csv")
        if not path.exists():
            path = args.folder / (name.replace("_", "-") + ".csv")
        return pd.read_csv(path)

    d = read("train_test").sort_values("date", kind="stable")
    loads = read("validation")
    chart = read("december_chart_inputs")
    template = read("validation_predictions_template")
    validate(d, loads, template, chart)
    if args.folder.resolve() == args.out.resolve():
        raise ValueError("Use a separate output directory to preserve chart inputs")
    out = args.out / "results"
    out.mkdir(parents=True, exist_ok=True)
    if args.quick:
        winner = select(pd.read_csv(Path(__file__).parent / "results/windows.csv"))
    else:
        audit(d, loads, out)
        winner = backtest(d, out)
        city_stress(d, winner, out)
    print("Selected", winner)
    submit(d, loads, template, chart, winner, args.out)


if __name__ == "__main__":
    main()
