# Freight rate prediction

The submission is [validation_predictions.csv](validation_predictions.csv). Results from three forward backtests are in [results.txt](results.txt). All errors are in dollars per load. Bias is prediction minus actual.

## Reproduce

Use Python 3.12 in a fresh virtual environment. Place the organizer's unmodified scorer at ../inputs/score.py and the four CSVs in ../inputs/data/ with these names (rename hyphens to underscores).

- train_test.csv
- validation.csv
- validation_predictions_template.csv
- december_chart_inputs.csv

Run from the repository root on CPU.

```sh
python -m pip install -r requirements.txt
python model.py ../inputs/data
python ../inputs/score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs.csv
```

The script writes both completed CSVs here, preserving the original inputs. The scorer creates scorer_results/candidate_december.png and checks format and coverage. Spotter holds the final labels.

## Design

Compare a constant median rate per mile, robust ridge (six reweighted fits), L1 LightGBM and their equal blend. Select by mean dollar MAE across May-June and July-August. September-October is a later diagnostic window, excluded from selection. Descriptive exploration covered all labeled months. Fit preprocessing separately on each historical window. Refit on January-October for November-December. Unknown city and lane categories become missing in LightGBM, with supplied coordinates still available. Assume market_index is available at quote time. December scenarios use historical city coordinates and the median market index of the last 4,500 training rows.

Codex assisted with implementation, analysis and documentation.

## Checks

Run `python -m unittest -v` with the inputs in the layout above. Tests cover feature exclusions, historical imputation, unseen cities, prediction order, and submission integrity.

A post-selection sensitivity check weighted the LightGBM loss by distance (pass `sample_weight=history.distance / history.distance.mean()` to `tree.fit`). Dollar MAE was 125.27, 149.52 and 115.35 across the three windows. The improvement was inconsistent, so the original selection and submission were kept. To reproduce the report's tail diagnostic in `evaluate`, use `e = err["tree"]`, then `e.median()`, `e.abs().median()` and `e.pow(2).nlargest(95).sum() / e.pow(2).sum()` on September-October.
