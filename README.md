# Freight rate prediction

[Download the 12,000 predictions](validation_predictions.csv) · [Compare candidates](results/windows.csv) · [Inspect error by subgroup](results/segments.csv)

Distance-weighted LightGBM averaged $137.40 absolute error per load across the two selection windows, narrowly ahead of unweighted LightGBM ($139.03). The unweighted tree did better at all three other cutoffs. The selected model averaged $115.35 absolute error and $86.66 underpricing in September–October. These are historical results. Final accuracy is unknown.

## Reproduce on CPU

Use Python 3.12 in a fresh virtual environment. Keep the organizer's scorer at `../inputs/score.py` and four CSVs under `../inputs/data/`. Use `train_test.csv`, `validation.csv`, `validation_predictions_template.csv` and `december_chart_inputs.csv`. The CLI also accepts the original hyphenated attachment names. The integration tests expect underscores.

From this repository, run:

```sh
python -m pip install -r requirements.txt
python model.py ../inputs/data
python ../inputs/score.py --predictions validation_predictions.csv --december-predictions december_chart_inputs.csv
python report.py
python -m unittest -v
```

The full run writes aggregate results, completed CSVs, the official PNG and a five-page PDF. The PDF narrative is specific to this dataset and experiment. Use `python model.py ../inputs/data --quick` to skip the benchmark and refit the winner using the checked-in scores. Add `--out trial` to the model command to write a separate run. Adjust scorer paths accordingly. The report renderer expects results and scorer output in this directory.

Without the private inputs, run `python -m unittest test_protocol -v` for the synthetic tests. Source data and the organizer's chart template and scorer are excluded from the repository.

## Experimental protocol

Training expands from January up to each two-month window in 2025. Rank candidates using the equally weighted mean of May–June and July–August dollar MAE. September–October is diagnostic. June–July and August–September overlap other windows and check sensitivity to the cutoff. They do not enter the ranking. All labeled months informed descriptive analysis, and earlier results were visible when the experiment was expanded. No window should be treated as an independent final evaluation. Spotter alone holds the final prices. Its script checks file structure and draws the December chart.

### Candidate definitions

| Key | Method |
|---|---|
| baseline | Historical median dollars per mile times distance |
| tree | L1 LightGBM on dollars per mile, 450 rounds |
| direct | Same learner on total dollars |
| weighted | Per-mile loss weighted by distance, proportional to absolute dollar loss |
| no_market | Per-mile tree without the market index |
| ridge | Six reweighted ridge fits with Huber threshold 0.25 dollars per mile |
| anchored | Ridge with weekly effects replacing the linear time and market terms. Future rows carry the last observed week. |
| catboost | CatBoost on dollars per mile with absolute loss, 600 rounds |
| blend / anchored_blend | Equal mix of tree and the respective ridge variant |
| with_quote / weight_missing | Tree sensitivity checks only. Add the quote or impute negative weights as missing. |

The fitted encoders, coordinate lookups, medians and scalers use only the training window. Load IDs are join keys. Price outliers remain in training and evaluation. The market index, where used, is assumed available at quote time. Missing values use the last 4,500 historical rows. The chart uses historical coordinates and that fixed market assumption. Only the date changes.

### Evidence

- `explore.py` writes counts and missingness, numeric ranges, and correlations by month and equipment.
- `windows.csv` records every candidate and cutoff. Start is the first test month. Bias is prediction minus actual. MedAE is median absolute error. Tail share is the fraction of squared error from the largest 1% of misses.
- `segments.csv` repeats the metrics by equipment, calendar month and mileage. Short is up to 500 miles, medium is over 500 through 1,500 and long is over 1,500.
- `city_stress.csv` compares identical September–October loads before and after removing four seeded cities from training. This also reduces sample size. It is a stress test, not an estimate of final accuracy.

Optional paired check: run `python stability.py ../inputs/data/train_test.csv`. Resample seven-day blocks within each selection window 5,000 times, pairing both predictions on the same loads. The central 95% range of weighted minus unweighted MAE is -$2.40 to -$0.82. This describes only those two periods and fitted models. It does not capture model selection or a shift in future conditions. The other three cutoffs reverse the ordering.

Codex wrote the implementation, ran the experiments and drafted the report.
