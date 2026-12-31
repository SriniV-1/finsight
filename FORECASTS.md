# Revenue replay and forecast ledger

## Replay without a network connection

Use Python 3.12, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0. The private run archive accompanying the [study report](evidence/2026Q3/) includes the normalized input, all 12,461 dated USD revenue and inventory facts retained for this experiment. The snapshot preserves earlier and later revisions within the extract. Its latest filing is dated December 18, 2026. A later refresh can change coverage.

Copy the private evidence/2026Q3 folder into the repository root, or generate a new snapshot as described below. The historical collision map applies only to the original reconstruction. Run from the repository root with unused output paths.

```sh
mkdir -p data
INPUT=evidence/2026Q3/forecast-inputs.csv.gz
python -m finsight.study data/replay --db "$INPUT" --through 2026-12-30 --end 2026Q3
FINSIGHT_DB="$INPUT" python -m finsight.forecast --end 2026Q3 --audit-csv data/coverage.csv --csv data/check.csv
python -m finsight.legacy_replay data/legacy.csv --db "$INPUT" --through 2026-12-30 --end 2026Q3 --choices evidence/2026Q3/legacy-collisions.csv
```

The first command runs the study. The second checks the day-60 model through the standalone forecaster. The last reconstructs the old method with revised values, no inventory and no label timing controls. Its period map records the original replay's selection in 69 ambiguous calendar quarters. The old SQL pivot used its last row without ordering by period end. In 28 cases this chose the earlier end. The replay reproduces this particular reconstruction. Other archives need their own selection records.

## Read the evidence

- `coverage.csv` records eligible firms, paired firms, missing outcomes, training counts and cutoffs. Each requested quarter must have training data and at least 25 paired firms. A thin quarter stops the run before fitting.
- `predictions.csv` records features, labels, all five methods and absolute percentage errors as fractions. The feature columns `yoy_1`, `qoq_1`, `inventory_yoy_1` and `sector_yoy_1` refer to the quarter indicated by `lag`. Missing inventory growth is zero. Growth multiplies last year's same-quarter revenue by the most recent available year-over-year factor. Ridge uses scaled features. Extra Trees uses 128 trees with four observations minimum per leaf. The gradient booster uses the existing Huber model.
- `diagnostics.csv` compares four gradient boosters. For each day, keep only training and evaluation observations available with both feature vintages. Freeze the same reporting lag and actual revenue across all four arms. Replace features and the reference-year base with values available by the archive end for the two `late` arms. Set inventory growth to zero in both `no_inventory` arms. The matched training sample can shrink, so its as-of score may differ from the full score. The late arms intentionally use future information and never feed the live ledger.
- `summary.csv` reports mean and median absolute percentage error and total absolute dollar error divided by total revenue (WAPE). Negative paired differences mean lower error than the reference. The exploratory 95% interval resamples tickers and quarters separately with replacement and multiplies their observation weights over 2,000 draws. Eight quarters provide little information on serial dependence or regime changes. Intervals do not account for model selection.
- `manifest.json` fingerprints the exact normalized facts, code, packages and generated tables. Compare file digests within the same environment. Numerical and CSV output can differ between library versions.

Day 0 closes at 23:59:59 New York time on the day before the target calendar quarter. Days 30 and 60 use that numbered day's close. Days 0 and 30 can use a two-quarter lag when one-quarter features are unavailable. Day 60 retains the original corrected one-quarter rule. Exclude firms with reported target revenue. Freeze positive revenue at day 60 of the following quarter. Train only on labels whose cutoff has passed. The common-horizon comparison uses the intersection of scored firms per quarter and requires 25 in every quarter. A horizon comparison includes changes to the available history and training cohorts.

Companyfacts provides daily filing dates. Fiscal calendars vary, so certain periods can have ended before the forecast. The universe uses today's ticker list and excludes late outcomes, which can introduce selection bias. A separate prospective ledger and independent future quarters are needed to validate generalization.

## Refresh the source

Set `FINSIGHT_UA` to your name and contact email as required by SEC. Use a new SQLite path to keep previous archives intact. Keep raw responses and database privately for audit. Record the retrieval date and restrict the export to completed filing days.

```sh
FINSIGHT_DB=data/new.db python -m finsight.ingest --min-fy 2016
python -m finsight.snapshot data/revenue.csv.gz --db data/new.db --through YYYY-MM-DD
```

The 2016 filter applies to filing fiscal year. Comparative values can refer to earlier years. The compressed CSV stores only the fields needed for revenue forecasts. Its normalized digest covers uncompressed values.

## Prospectively freeze and score

Refresh the SEC archive first and verify its filing coverage. The historical sample cannot establish present coverage. Freeze on the first New York calendar day following the chosen cutoff, for example January 1 for the upcoming calendar Q1 day-0 forecast. Use the date-specific ledger folder once.

```sh
python -m finsight.ledger --db data/new.db freeze data/issue --day 0
```

Publish the printed SHA-256 and issuance time to an independently timestamped record before earnings releases. A local manifest alone cannot prove when a forecast was made. Save the original forecast rows, database and manifest. After the day-60 outcome cutoff of the following quarter, refresh the database into a new path. Supply the digest from the external record.

```sh
python -m finsight.ledger --db data/updated.db score data/issue PUBLISHED_DIGEST data/score
```

Scoring checks both file hashes and the scheduled label cutoff. Every issued row remains in `outcomes.csv`, including exclusions. The summary requires 25 positive paired outcomes. No model is refitted.
