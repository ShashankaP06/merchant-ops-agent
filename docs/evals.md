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
Golden set: 21 cases (scripted, now=2026-12-01T12:00:00)

  PASS   triage-30d-default                 8/8 checks
  ...
By scorer:
  outcome             21/21  100.0%
  order_coverage      11/11  100.0%
  ...
21 passed, 0 failed, 0 errors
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

| Issue `kind` | Meaning |
|---|---|
| `invented_id` | the model used an order ID no tool returned (item dropped) |
| `duplicate` | the model listed the same order twice |
| `bad_item` | an item in the model's answer is not a JSON object |
| `unknown_recovery` | the model used a recovery action that does not exist |
| `wrong_recovery` | the model's recovery disagrees with the playbook |
| `omitted` | the model skipped an order the tools returned |
| `unusable_output` | the model's answer could not be used at all |
| `llm_unavailable` | every LLM provider failed |
| `no_data` | the failed-payment list was never fetched |
| `ungrounded_summary` | the summary named an order ID or a ₹ amount no tool returned, so the merchant saw the code summary instead (also lists the bad `order_ids` and `amounts`) |

### Grounded summaries and answers

The model writes prose for the merchant, so it is checked at runtime, not only
in evals (`merchant_ops/grounding.py`):

- **Triage summary:** every order ID must be one a tool returned (any spelling,
  `ord_1074` = `ORD-1074`), and every ₹ amount must equal an order's amount, the
  total shown, the total fetched or a per-reason total. Paise must be exact;
  whole rupees may round by up to ₹0.50. "about ₹2,100" for ₹2,097 fails. A
  failing summary is replaced by `_code_summary`, never edited.
- **`run_agent` answers:** order IDs only (from the question or a tool), and a
  failing answer becomes a fixed "couldn't check" message with
  `stop_reason: "ungrounded"`. Amounts aren't checked, because free answers
  compute figures (sums, differences) that no tool returned.

Cases `triage-summary-grounded`, `triage-summary-invents-id`,
`triage-summary-wrong-total` and `ask-answer-invents-id` fail if either guard is
removed. Once cassettes are recorded (#23), the share of replayed triage runs
with an `ungrounded_summary` issue is how often a real model makes things up.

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
5. Refresh the baseline so the new case is part of the bar (see below).

## The CI gate

`python -m merchant_ops.evals --check` decides whether a run is good enough to
merge. The `evals` job in `.github/workflows/ci.yml` runs it on every PR with
no API key, so it works on fork PRs too (they never get secrets).

```
Eval gate (scripted mode):
  ok    outcome             100% (needs 100%)
  FAIL  privacy              94% (needs 100%, hard rule)
  ...
Compared with the baseline (evals/baselines/scripted.json), latency aside:
  Worse: ask-duplicate-customer (pass -> fail) now fails privacy; checks 5/5 -> 4/5

Evals regressed. The gate failed because:
  - hard rule privacy broken in ask-duplicate-customer (must pass every case)
```

### Thresholds: hard rules vs rates

[`evals/thresholds.json`](../evals/thresholds.json) holds two kinds of limit:

- `hard_rules`: scorers that must pass on **every** case (`no_invented_ids`,
  `privacy`). Some mistakes are never acceptable at any rate: in the example
  above privacy is at 94%, which a 90% rate would have let through.
- `min_rates`: the lowest pass rate (passed / cases that scorer checked) for
  quality scorers. A real model wobbles a little, and a gate that fails at
  random gets ignored, then deleted, so these leave some slack.
- `modes.<mode>.min_rates` overrides the rates for one mode. The scripted model
  is deterministic, so in `scripted` mode every rate is 100%: any drop there is
  a bug in our code, not model wobble.
- `max_errors` (0): a case that crashed, or whose cassette is stale, proves
  nothing, so it breaks the gate instead of quietly not counting.

A scorer that no case checked also breaks the gate: an empty rule isn't a pass.

Exit codes with `--check`: `0` the gate holds, `1` a limit is broken (the
reasons are printed in plain words), `2` the golden set or thresholds file is
broken. Without `--check` the old codes apply (any failed check is `1`).

### The baseline

`evals/baselines/<mode>.json` is the report of the last good run, minus
latency (`runner.stable`), the one field that changes between identical runs.
`--check` lists the cases that got **worse** or **better** against it, plus
cases whose model calls, tool calls or tokens changed. The diff explains a
failure; the thresholds decide it, so a missing or outdated baseline never
fails CI by itself.

To raise the bar on purpose (a fixed case, a new case, fewer model calls):

```bash
python -m merchant_ops.evals --update-baseline      # refuses if the gate fails
git add evals/baselines && git commit -m "Raise the eval baseline"
```

The baseline change then shows up in the PR diff, where a reviewer can see it.

### Scorecard on the PR

`--summary "$GITHUB_STEP_SUMMARY"` appends a Markdown scorecard (verdict,
reasons, per-scorer table, baseline diff, every case) to the job summary, and
the job uploads `data/evals/report.json` as the `eval-report` artifact.

### Scripted now, replay once cassettes exist

CI gates in scripted mode until real cassettes are committed. Then switching to
the real model's recorded answers is one flag in `ci.yml` plus its baseline:

```bash
python -m merchant_ops.evals --record --provider groq --pause 3
python -m merchant_ops.evals --replay --update-baseline
# ci.yml: python -m merchant_ops.evals --replay --check --summary "$GITHUB_STEP_SUMMARY"
```

In replay mode a stale cassette (a prompt or tool schema changed since
recording) fails the gate with the case to re-record.

### Live evals (manual)

`.github/workflows/live-evals.yml` runs `--live --check` against real providers
using the `GROQ_API_KEY` / `GEMINI_API_KEY` repository secrets. Start it from
Actions → Live evals → Run workflow. It reports in the job summary and as an
artifact, and never blocks a merge.
