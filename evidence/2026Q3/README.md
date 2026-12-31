# Revenue study through 2026 Q3

Data source: [SEC Companyfacts](https://www.sec.gov/search-filings/edgar-application-programming-interfaces).
This reconstruction used the repository's 50 tickers and FY 2016 onward,
retrieved on December 31, 2026. There were 794,866 raw facts. The reduced
replay input uses 12,461 revenue and inventory facts, with filing dates
through December 18. The analysis excludes filings after December 30.
The exact original database was unavailable.

## Results

Day 60 is an in-quarter estimate of unreported revenue. Only positive outcomes
observed by the next quarter's day 60 are scored. All methods use the same
company-quarters in each comparison. WAPE weights large companies more heavily.

| Method | 8 quarters, MAPE | 8 quarters, WAPE | 24 quarters, MAPE | 24 quarters, WAPE |
|---|---:|---:|---:|---:|
| Seasonal | 17.67% | 26.97% | 21.24% | 22.98% |
| Growth adjusted | 8.98% | 9.32% | 11.81% | 9.43% |
| Ridge | 7.99% | 11.05% | 10.56% | 10.34% |
| Extra Trees | 8.67% | 13.12% | 11.06% | 11.34% |
| Gradient boosting | 8.15% | 11.36% | 10.05% | 10.07% |

- Primary window, 2024 Q4 to 2026 Q3. Of 335 eligible observations, 324
  from 47 firms had timely outcomes. Boosting beat growth on mean absolute
  percentage error in seven of eight quarters. Its paired difference was
  -0.84 percentage points (exploratory 95% interval -2.26 to +0.61).
  Ridge's difference was -0.99 (-2.16 to +0.12). Neither is a decisive win.
- Extended sensitivity check, 2020 Q4 to 2026 Q3. Among 853 forecasts across
  50 firms, boosting averaged 1.76 percentage points less error than growth
  (interval -3.24 to -0.41). These 24 quarters include the primary window.
  This retrospective extension is not a fresh out-of-sample confirmation.
  Growth won on WAPE in both windows.
- Information timing. For 312 observations shared by all three horizons,
  boosting MAPE was 11.27% at the prior quarter close, 10.43% on day 30 and
  8.07% on day 60. Timing, available lags and training cohorts all change.
- Historical reproduction. The old implementation at 3b05a3f3 gave 7.6495%
  across 365 forecasts on the new extract, close to the published 7.7%.
  The reconstructed legacy replay matched the old code on this extract.
  The difference from 8.15% cannot be assigned solely to restatements.

## Controlled eight-quarter diagnosis

For the same 324 test rows, two SYNA training observations from 2020 Q3 and
Q4 lack comparable revised features. Excluding those rows from every arm
gives the following MAPE. The late-data arms intentionally use later revisions.

| Features | Inventory | No inventory |
|---|---:|---:|
| As of each forecast date | 8.09% | 8.04% |
| Latest revisions | 8.25% | 8.14% |

All paired intervals against the first cell include zero. The inventory
feature showed little benefit in this window. Late features changed the
predictions without consistently lowering error. The historical comparison
also changed firm coverage, label availability and fiscal-period selection.

## Reproduction

See [the protocol](../../FORECASTS.md) for input preparation, limitations,
the original eight-quarter run and the prospective ledger. Input and row-level
outputs stay in the private run archive. The extended command is

```sh
python -m finsight.study data/extended --db evidence/2026Q3/forecast-inputs.csv.gz --through 2026-12-30 --end 2026Q3 --quarters 24 --days 60
```

The compact gzip SHA-256 is
`bce075c2a47551c1aa4049b81385e9dee7bfb3113f809862d47e6505802c4b12`.
On the eight-quarter replay, the input archive and raw SQLite runs produced
byte-identical coverage, prediction, diagnostic and summary CSVs.
