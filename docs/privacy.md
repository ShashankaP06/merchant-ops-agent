# What customer data the model may see

The agent sends tool results to an LLM provider. Groq and Gemini are third parties; only Ollama runs on our machine. India's DPDP Act 2023 asks for **purpose limitation** and **data minimisation**: share only the personal data the task needs. This note records what that means for each customer field.

## Policy for `get_customer`

| Field | Model sees | Why |
|---|---|---|
| `customer_id` | Yes | Needed to join orders and customers. An internal number, not contact data. |
| `name` | Yes | Lets the summary say who a failure affects. It is not enough on its own to contact someone. |
| `duplicate_record_ids` | Yes | Helps the model explain merged records. Internal IDs only. |
| `emails` | **No**, replaced by `has_email` and `email_count` | Picking a recovery step does not need the address. "Do we have an email?" is enough to reason about. |
| `phone` | **No**, replaced by `has_phone` | Same reason as emails. |

The rule behind it: **the model decides, our code contacts.** When Week 3 sends a reminder, our code looks up the real email or phone after a human approves the action. The model never needs the raw values.

We drop the fields rather than mask them (`r***@gmail.com`). A mask still leaks part of the value, and the model makes the same decisions from a yes/no flag.

## Where the policy lives

- `agent_tools.model_view(name, result)` is the single place that decides what part of a tool result the model may see. `run_tool` passes every result through it, so a tool cannot skip it. A new tool that returns personal data must be added to `_MODEL_VIEWS`. `tests/test_privacy.py` checks that no tool result contains a seeded email or phone.
- `agent_tools.redact(text)` masks anything shaped like an email or an Indian phone number. `run_agent` applies it to the `arguments` and `result` of every trace entry, so traces are safe to log even if a model types personal data into its arguments.
- `tools.py` is unchanged. Our own code still gets the full record from it.

## The MCP server

Since ticket #12 (GitHub issue #20) the MCP server follows the same policy. Its tools call `run_tool`, so Claude Desktop and any other MCP client get `has_email`, `email_count` and `has_phone`, not the contact details. The reason is the same as for the agent: an MCP client sends tool results to its own model provider, which is a third party for the merchant. Our own code (for example the Week 3 reminder sender) reads the full record from `tools.py`. `tests/test_tool_contract.py` checks that both ways in return the same customer view.

## Sending (Week 3)

Contact details are used in exactly one place: `sending.send_approved`, after a person has approved a proposal.

- Proposals (`data/actions.db`) store no name, email or phone: only the order, amount, reason and the message text from code templates.
- At send time, `sending.recipient` reads the customer with `tools.get_customer` (code, not the model) and picks the first email, else the phone. The latest record is used, so a corrected address is picked up.
- The full address goes only to the sender (the local outbox in this repo, an email/SMS provider in production).
- Everything else gets a masked form (`d***@example.com`, `******3210`): the send results, the CLI output and the audit log. Sender errors are logged through `redact`.

The outbox file holds full addresses, like a provider's delivery log would. It is under `data/`, which is git-ignored.

The `propose_recovery` and `list_pending_actions` tools (ticket #17) return proposals, which hold no contact details, so MCP clients and models still never see an email or phone. `tests/test_privacy.py` covers them.

## Traces (ticket #21)

Traces (`data/traces.jsonl`, see `tracing.py`) are logs, so they follow the same rule as the agent's tool-call trace:

- Every span attribute goes through `tracing.clean`: `redact` (emails, phone numbers), `redact_secrets` (Groq/Gemini/OpenAI-style keys, bearer tokens) and a 300-character cap.
- Prompts, model answers and tool results are not recorded at all, only their shape (step, tool name, outcome, result size, tokens). Tool arguments and the merchant's question are recorded, redacted, because they are what you need to debug a wrong answer.
- API keys never reach a span: they live in request headers, which are not recorded.
- `tests/test_tracing.py` plants an email, a phone number and a key in a run and checks that none of them reaches the file.

## Not covered yet

- Personal data the merchant types into the question itself goes to the model as written.
- The final answer is not scrubbed. The model never receives contact details, so it can only repeat what the merchant typed.
