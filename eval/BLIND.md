# Challenge v1

This is a small diagnostic set. Keep all eight cases, including both questions with insufficient evidence. Freeze the project revision, raw SEC database and model version before generating responses. The workflow runs offline and imports model outputs. It makes no API calls.

1. After ingesting AMD, INTC and NVDA, run `python -m eval.blind prepare data/challenge`. The directory must be new. Each packet includes the original period dates, filing accession, SEC index link, revenue and operating income in dollars. Each source comes from the earliest matching filing within 100 days of period end. Missing data stops preparation. Keep `gold.jsonl` private.
2. Give each system only the matching record from `packets.jsonl`. Keep the same model, temperature, output limit and evidence. The agent may query a local copy of those rows for arithmetic. Disable other retrieval and log calls. The single prompt receives the same rows verbatim. The existing unrestricted `eval.run` systems access different evidence and are unsuitable for this comparison. Packet hashes check pairing, so audit the actual model inputs separately.
3. Save one JSON object per question in each of `agent.jsonl` and `stuffed.jsonl` in the challenge directory. Include `id`, `packet_id`, `model`, `answer`, `seconds` and `cost_usd`. Record full end-to-end time and actual spend including retries. Use zero only for genuinely free inference. Keep raw transcripts, retry counts and billing records privately.
4. Run `python -m eval.blind blind data/challenge`. Give the reviewer only `review.jsonl`. Keep the random mapping in `private.jsonl` separate. Stylistic clues can still reveal the system.
5. For each sentence and final answer, open the referenced SEC filings and check issuer, dates, units, arithmetic, direction and citation. Mark `label` as `supported` only if every assertion in that row follows from the cited evidence. Use `unsupported` for contradictions, fabricated or missing citations, and `unclear` when verification is impossible. An explicit abstention is supported when the packet lacks required data. Enter the accession, statement, line item or missing evidence and reasoning in `evidence_note`. Preserve all other fields.
6. Replace the review copy with the completed labels, then run `python -m eval.blind report data/challenge`. It requires every label and note. The summary separates numerical accuracy, support, correct and false abstentions, median latency and total cost. `scored.jsonl` retains all cases for inspection. Start a new directory for a new run.

Dollar answers use full dollars and a 1% tolerance. Percent and percentage-point answers allow 0.15 points or 1% relative error, whichever is larger. A nonzero change must have the correct sign even within the numeric tolerance. The last line must explicitly say `ANSWER: ABSTAIN` to count as an abstention. For example, the original COHU case had a gold change of −36.8592%. Reporting +36.9% fails even if the source contains the magnitude. The new tests cover that sign error.

## Optional two-reader adjudication

After blinding, keep the original ungraded `review.jsonl` intact. Give a separate copy to each independent reviewer. Collect their completed copies as `first.jsonl` and `second.jsonl`. Keep names, private mappings, raw model transcripts and answer keys out of the review files.

1. Run `python -m eval.review triage data/challenge`. This locks both grade sets and creates `disputes.jsonl` with only disputed claims and no prior decisions.
2. Have a third independent reader complete the disputed rows using the same rubric. If there are no disputes, retain the empty file.
3. Run `python -m eval.review finalize data/challenge` instead of the single-reader report. It checks unchanged initial grades, content and evidence notes, then emits `scored.jsonl` and `agreement.json`. The latter reports initial raw agreement, Cohen's kappa (null when undefined) and per-question paired outcomes requiring a correct answer and support for every claim.

Reviewers must verify filings independently. The software checks record consistency and cannot establish reviewer independence or factual support on its own.
