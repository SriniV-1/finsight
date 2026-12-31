# FinSight

An agent that answers variance questions about 50 US semiconductor companies ("why did NVIDIA's gross margin change in fiscal 2025?") from SEC filings and checks its citations.

## How it works

```
SEC EDGAR ──> ingest.py   10 years of XBRL facts, 50 firms (~790k facts)
          ──> mdna.py     Item 7 (MD&A) from 490 of 491 10-Ks, chunked into SQLite FTS5
metrics.py ─> annual + quarterly tables (13 metrics; Q4 = full year minus Q1-Q3)

agent.py (LangGraph)
  agent ──tool calls──> tools: sql (read-only SELECT)  |  search_filings (MD&A full-text)
    │                    each result gets a source id [S1], [S2], ...
    └──answer──> verify: cite.check() ──fails──> back to agent with the problems (max 2 rounds)
```

**The citation check** (`finsight/cite.py`) checks prose sentences and skips short fragments and the final machine-readable answer. A claim fails if it has no citation, cites a source that doesn't exist, states a number that isn't in its cited sources, quotes text that isn't in them word for word, or (for explanation sentences without numbers) uses key words that mostly don't appear in the passage it cites. The prompt tells the model to do all arithmetic in SQL, so derived numbers like margins and growth rates appear in a source and can be checked.

The LLM only plans tool calls and writes prose. Data, queries, checking, grading and forecasting are plain code. The model is one setting (`FINSIGHT_MODEL`, default `groq:openai/gpt-oss-120b`).

## Results

### Question answering (150 questions)

150 questions are generated from templates over the annual table (`eval/make_questions.py`): lookups, margins, margin changes, growth rates, R&D intensity and three-way comparisons, each with an answer computed in SQL. A numeric answer is correct within 1% (or 0.15 points for percentages). Same model for all three systems. `python -m eval.run --report` rescores the saved answers with the current citation check.

| System | Accuracy | Citation flags | Answers with any |
|---|---|---|---|
| **Agent** (tools + citation check) | **99.3%** (149/150) | **8** | **6/150** |
| Single prompt, data pasted in, no tools | 99.3% (149/150) | 307 | 130/150 |
| Single prompt, no data | 3.3% (5/150) | 412 | 150/150 |

### Paired audit of saved answers

Run `python -m eval.audit` offline to reparse both saved responses for each question, recompute numeric grades and citation flags, and check for missing, duplicate or mismatched IDs. Use `--json` for file hashes, flagged IDs and the two failure records. The legacy dollar grader accepts dollars, thousands, millions or billions.

| Question IDs | Agent correct | Pasted-data prompt correct | Both correct | Only agent correct | Only prompt correct |
|---|---|---|---|---|---|
| 1–30, development | 29/30 | 30/30 | 29 | None | #29 |
| 31–150, remaining | 120/120 | 119/120 | 119 | #133 | None |
| All | 149/150 | 149/150 | 148 | #133 | #29 |

Both errors were signs dropped in the final number. On #29 the agent described Cohu’s revenue decline but returned +36.9% against −36.8592%. On #133 the prompt described a SiTime net loss but returned +$93,601,000 against −$93,601,000.

On questions 31–150 the citation rules flagged 6 agent answers and 103 prompt answers. Median recorded latency was 8.05 and 6.25 seconds respectively. The agent can cite computed SQL results while the prompt sees raw tables. These flags measure matching against different intermediate sources. They cannot establish filing support. The saved runs lack comparable cost records, and one extra correct answer is weak evidence for choosing the agent.

### Blinded filing review

[Eight fixed challenges](eval/challenge.jsonl) cover cross-filing comparisons, conflicting periods, signed changes and abstention. The [offline protocol](eval/BLIND.md) separates numeric scoring from independent review. The new comparison has no model runs or human labels yet.

### Revenue forecasting

The original 2024Q4–2026Q3 backtest covered 365 forecasts. It used latest-version facts, potentially including later restatements. **These historical results do not establish real-time performance.** The corrected run needs the raw SEC database. Its change from 7.7% remains unmeasured.

| Model | Historical MAPE | Historical median APE |
|---|---|---|
| Gradient boosting | 7.7% | 5.5% |
| Last year's quarter × last quarter's year-over-year growth | 8.9% | |
| Seasonal-naive (same quarter last year) | 18.3% | 14.9% |

The forecast now uses filings available by 23:59:59 New York time on day 60 of each target calendar quarter. Companyfacts supplies filing dates only. This is an in-quarter estimate for unreported revenue. Fiscal quarter ends vary, so some periods may have ended by then. Each snapshot selects concepts and revisions, derives Q4, reads inventory balances and computes the median growth of reporting firms. Missing inventory growth defaults to zero. The old quarterly table omitted inventory balances.

Each target is valued at the following cutoff. Late or missing outcomes are excluded from scoring, and only labels available by the forecast date enter training. The three methods share every evaluated company, period and cutoff. The default uses the latest eight eligible quarters with at least 25 firms each. To request the original dates and export the predictions, run

```sh
python -m finsight.forecast --end 2026Q3 --audit-csv data/coverage.csv --csv data/paired.csv
```

The fixed window covers eight consecutive quarters from 2024Q4 through 2026Q3. Each needs at least 25 distinct firms with both eligible inputs and a positive revenue outcome by the next cutoff. The coverage CSV lists both cutoffs, eligible firms, paired firms, missing outcomes, training rows and status by quarter. A thin or unscorable quarter stops the fixed run before fitting or exporting predictions. The rolling default also stops if fewer than eight eligible quarters exist.

On success the command reports the numerical difference from the historical MAPE. Changes in the roster, data coverage and inventory feature can also affect it. Retain the source database and both CSVs together. The universe uses today's ticker list and the history available in the local extract.

## Run it

```
python -m venv .venv && .venv/bin/pip install -r requirements.txt
echo "GROQ_API_KEY=..." > .env                 # free key from console.groq.com
python -m finsight.ingest                      # XBRL facts, ~35 s
python -m finsight.mdna                        # MD&A text, ~15 min
python -m finsight.metrics                     # annual + quarterly tables
python -m finsight.agent "Why did AMD's operating margin change in fiscal 2024?"
python -m finsight.forecast NVDA
streamlit run app.py                           # dashboard
python -m eval.run --all                       # eval, resumable
pytest -q                                      # no API key needed
```

Docker: `docker build -t finsight . && docker run -p 8501:8501 -v "$PWD/data:/app/data" --env-file .env finsight` (builds the data on first run).

SEC asks automated clients for a contact in the User-Agent: set `FINSIGHT_UA="Your Name you@domain"`.

## Tests

`pytest` covers everything that doesn't need the LLM, and runs in GitHub Actions on every push: the citation check (numbers, quotes, explanations, unicode quirks), that SQL is read-only, MD&A extraction skipping the table of contents and inline references, Q4 derivation, and that forecast features only use past data.

## Limits

- Segment revenue (data center, gaming, ...) is not in SEC's company-facts API, so forecasting is on total company revenue. Segment data needs the filings' XBRL instance documents.
- The questions are templated, not written by analysts, and none of them is a "why" question, so explanation quality is checked by the citation rules but not graded for accuracy.
- The explanation check is word overlap, not meaning: it catches made-up reasons, not a subtle misreading of a passage that uses the same words.
- Qorvo is not in SEC's ticker list, so the 50 firms are the list in `finsight/ingest.py`.
- SEC's `fy` field is the fiscal year of the filing, not the period; `annual.fiscal_year` is the calendar year the fiscal period ends in.
- The Dockerfile has not been built and tested yet.
