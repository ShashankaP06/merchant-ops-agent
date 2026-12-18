# Cassettes

Recorded real-model answers for the golden set, one file per case. Made by

```bash
python -m merchant_ops.evals --record --provider groq --pause 3
```

and replayed offline by `python -m merchant_ops.evals --replay`. Don't edit
them by hand: a replay checks each request against its hash, so re-record
instead. See [docs/evals.md](../../docs/evals.md).
