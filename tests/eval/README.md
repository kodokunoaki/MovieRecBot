# Russian chat eval

Run the fixed 30 messages against each backend version using the same catalog,
model and settings. Each run starts fresh sessions. Messages with the same
`session` form an ordered conversation. The labels in [cases.json](cases.json)
describe the requested genres, exclusions, duration, rating and expected outcome.
When the API supplies card runtime and rating, the checker also compares their
displayed values with the independently fetched catalog entry.

From the repository root, capture the reference version, switch the running
backend to the candidate version, then capture again. Use a new output name
on each run. A nonzero exit after the summary means some cases failed.
The JSONL still contains their replies, catalog facts and failed checks.

```bash
mkdir -p .eval
uv run python -m tests.eval.capture .eval/baseline.jsonl
# Switch the running backend version here.
uv run python -m tests.eval.capture .eval/candidate.jsonl
uv run python -m tests.eval.review prepare .eval/baseline.jsonl .eval/candidate.jsonl .eval/review
```

Open `.eval/review/ballot.xlsx`. On the **Оценка** (Review) sheet, read the user's
request and both replies. Choose `A`, `B` or `ничья` (tie) in each yellow column.
**подбор** (selection) rates how well the films fit the request. **текст** (wording) rates
the clarity, specificity and naturalness of the Russian reply. For a clarification, rate
whether asking was appropriate and how clearly the question was phrased.
Use **Каталог** (Catalog) to check facts by ID. Save the workbook after voting.
Keep `key.json` separate from the reviewer until all votes are in.

```bash
uv run python -m tests.eval.review score .eval/review
```

The release check requires zero automatic failures, at least as many wins as
losses on each axis, and more wins on at least one. Historical one-vote ballots
keep their original scoring rule. `metrics.json` compares missing descriptions
and total cards, plus median and p95 latency of successful chat requests in
milliseconds. Latency excludes catalog verification. Timings are unavailable
for older captures. Generated runs and ballots stay local
under the ignored `.eval/` directory. Offline checks for the evaluator and
filters run with the existing unit-test CI job.

To score a CSV ballot instead, pass the path to `ballot.csv` to `score`.
