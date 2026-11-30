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

Open `.eval/review/ballot.xlsx`. On the **Оценка** sheet, read the viewer's
request and both replies. Choose `A` or `B` for the reply that better helps
choose a movie, or `ничья` when they are equally good or poor. Use the
**Каталог** sheet to check facts by row ID. Select the vote from the yellow
`выбор` cell and save the workbook. A/B positions vary by row.
Keep `key.json` separate from the reviewer until all votes are in.

```bash
uv run python -m tests.eval.review score .eval/review
```

The release check requires zero failed automatic cases and more human votes
for the candidate than the baseline. Generated runs and ballots stay local
under the ignored `.eval/` directory. Offline checks for the evaluator and
filters run with the existing unit-test CI job.

To score a CSV ballot instead, pass the path to `ballot.csv` to `score`.
