"""Golden-set evals: score the agent against answers we know are right.

- `evals/golden.jsonl` (repo root): the cases, one JSON object per line.
- `scorers.py`: one small pure function per property (coverage, recoveries,
  invented IDs, privacy, tool use, triage issues, answer facts).
- `scripted.py`: an offline stand-in for the model, so no API key is needed.
- `runner.py`: seeds a fixed DB, runs every case, prints a scorecard and
  writes a JSON report. `python -m merchant_ops.evals`.

See docs/evals.md.
"""
