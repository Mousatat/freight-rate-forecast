"""Reproducible data audit. No final labels or hidden-price proxies are used."""

import numpy as np
import pandas as pd


def audit(history, future, out):
    records = {}
    known = set(history.pickup) | set(history.delivery)
    lanes = set(zip(history.pickup, history.delivery))
    for label, frame in [("history", history), ("future", future)]:
        records[label] = dict(
            rows=len(frame),
            first_date=frame.date.min(),
            last_date=frame.date.max(),
            duplicate_ids=frame.load_id.duplicated().sum(),
            duplicate_records=frame.drop(columns="load_id").duplicated().sum(),
            cities=len(set(frame.pickup) | set(frame.delivery)),
            lanes=len(set(zip(frame.pickup, frame.delivery))),
            unseen_city_rows=(
                ~frame.pickup.isin(known) | ~frame.delivery.isin(known)
            ).sum(),
            unseen_lane_rows=sum(
                pair not in lanes for pair in zip(frame.pickup, frame.delivery)
            ),
            weight_negative=(frame.weight < 0).sum(),
            negative_magnitude_median=-frame.loc[frame.weight < 0, "weight"].median(),
            positive_weight_median=frame.loc[frame.weight > 0, "weight"].median(),
            **{
                f"{k}_nulls": v
                for k, v in frame.isna().sum().items()
                if k != "posted_rate"
            },
        )
    pd.DataFrame(records).to_csv(out / "audit.csv", index_label="check")
    h = history.assign(per_mile=history.posted_rate / history.distance)
    h.select_dtypes(include=np.number).describe(percentiles=[0.01, 0.5, 0.99]).T.to_csv(
        out / "ranges.csv", float_format="%.5f"
    )
    groups = [("all", h), *h.groupby(h.date.str[:7]), *h.groupby("equipment")]
    pd.DataFrame(
        [
            dict(
                group=key,
                rows=len(g),
                median_per_mile=g.per_mile.median(),
                distance_corr=g.distance.corr(g.posted_rate),
                quote_corr=g.quote_signal.corr(g.per_mile),
                index_corr=g.market_index.corr(g.per_mile),
            )
            for key, g in groups
        ]
    ).to_csv(out / "patterns.csv", index=False, float_format="%.6f")
