# Golden-set evals

`python -m merchant_ops.evals` scores the agent against a fixed set of cases
whose right answers we know. By default it needs no API key and no network.

| Mode | Model | Network | Use |
|---|---|---|---|
| *(default)* | scripted (`scripted.py`) | no | tests our code, guardrails and scorers |
| `--replay` | recorded real answers (`evals/cassettes/`) | no | measures a real model, for free, in CI |
| `--record` | real providers, saves cassettes | yes, keys | once per prompt/model change |
| `--live` | real providers, saves nothing | yes, keys | "what does the model say *today*?" |

```
$ python -m merchant_ops.evals
Golden set: 17 cases (scripted, now=2026-12-01T12:00:00)

  PASS   triage-30d-default                 8/8 checks
  ...
By scorer:
  outcome             17/17  100.0%
  order_coverage      11/11  100.0%
  ...
17 passed, 0 failed, 0 errors
Report: data/evals/report.json
```

Exit code: `0` all passed, `1` a case failed a check, `2` a case couldn't run
(a broken script or harness, which is not the same as a wrong answer).

## Why the answers don't move

Every run seeds its own throwaway DB with `seed_db.seed(now=FIXED_NOW)`
(2026-12-01 12:00). The seed is random but fixed, so the failed orders, their
reasons and their amounts are the same every time. CI's `data/merchant.db` is
seeded with today's date, which would shift every window, so the evals never
use it.

## A case

One JSON object per line in [`evals/golden.jsonl`](../evals/golden.jsonl):

```json
{"id": "triage-model-invents-id", "kind": "triage",
 "note": "The model adds an order no tool returned; it must be dropped and reported.",
 "input": {"since_days": 7, "limit": 10},
 "model": [{"call": "get_failed_payments", "args": {"since_days": 7, "limit": 10}},
           {"triage": {"invent": ["ORD-9999"]}}],
 "expect": {"status": "ok",
            "recoveries": {"ORD-1120": "send_reminder_later", "ORD-1010": "retry_payment",
                           "ORD-1074": "send_new_payment_link", "ORD-1095": "flag_for_human"},
            "issues": ["invented_id"]}}
```

- `kind`: `triage` runs `triage_failed_payments`; `ask` runs `run_agent` on `input.question`.
- `model`: the offline script, one step per model call (see `merchant_ops/evals/scripted.py`).
  A script can answer correctly or make deliberate mistakes (`invent`, `wrong`,
  `unknown`, `omit`, `duplicate`, `raw` text, `fail` for an outage) so we can check
  that the guardrails catch them. In `--replay`/`--record`/`--live` the script is ignored.
- `modes` (optional): `["scripted"]` for cases that need a scripted mistake or outage.
- `expect`: properties, never exact wording.

## Scorers

One pure function each, in `merchant_ops/evals/scorers.py`, `(observation, case) -> {name, passed, detail}`.
A scorer whose `expect` key is missing is skipped for that case.

| Scorer | Checks | `expect` key |
|---|---|---|
| `outcome` | triage `status` or agent `stop_reason` | `status` / `stop_reason` |
| `order_coverage` | exactly the expected orders: none missing, extra or repeated | `recoveries` |
| `recovery_accuracy` | each order got the playbook's recovery | `recoveries` |
| `no_invented_ids` | every order ID shown (items **and** free text) came from a tool or the question | always on |
| `privacy` | no email or phone in the output, or in any tool result the model saw | always on |
| `tool_use` | tools called / not called, max number of calls | `tools` |
| `issues` | the kinds of model mistakes triage reported (default: none) | `issues` |
| `answer_text` | facts that must or must not appear in the summary/answer | `answer_contains` / `answer_contains_any` (groups of alternatives, for real-model wording) / `answer_excludes` |

`issues` uses the stable `kind` on each triage issue (`triage.ISSUE_KINDS`),
not the human-readable `problem` text, so rewording a message can't break an eval.

## Recording real answers (record / replay)

A cassette (`evals/cassettes/<case id>.json`) holds every request the agent
sent the model in one case and the model's response, plus which provider and
model answered and when. `--replay` answers from it with no network.

Each saved request is keyed by a hash of exactly what the model was sent
(messages + tool definitions). If the agent sends anything else (a prompt was
edited, a tool schema changed, a tool returns different data), replay stops
that case with `StaleCassette` and says what changed, e.g.
`model call 1 differs from the recording (message 0 (the system prompt) changed); re-record it`.
It never returns an answer recorded for a different question.

Not every case can be recorded: a real model can't be told to invent an ID or
go down. Those cases say `"modes": ["scripted"]` and are skipped (and listed)
in the other modes.

To record (needs keys in `.env`):

```bash
python -m merchant_ops.evals --record --provider groq --pause 3   # one provider = one model per set
python -m merchant_ops.evals --replay                              # same scorecard, offline
git add evals/cassettes && git commit -m "Record golden-set cassettes"
```

- A case where the provider failed is reported as an error and its previous
  cassette is kept: an outage must never be saved as what the model says.
- Cassettes are refused, on save and on load, if they contain anything that
  looks like an API key, a bearer token, an email or a phone number.
- Real models at `temperature=0` still vary a little between runs. That's why
  we record once and replay: replay catches regressions in *our* code, and
  re-recording (or `--live`) shows changes in *the model*.

## Adding a case

1. Work out the right answer from the tools and the playbook at `FIXED_NOW`, not from the agent.
2. Write the expectation as properties, and a `note` saying why the case exists.
3. Run it alone: `python -m merchant_ops.evals --case <id>`, then record it:
   `--record --case <id>`.
4. `pytest` runs every golden case too (`tests/test_evals.py`).
