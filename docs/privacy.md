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
- `tools.py` is unchanged. Humans and our own code still get the full record from it.

## The MCP server

`mcp_server.py` still returns the full record. Its client is a person's own Claude Desktop, and that person is looking up their own customers. Whether it should share the agent's policy is part of ticket #12 (keeping the MCP and agent tool definitions in sync). Note that the client's model provider does see this data, so the trade-off should be revisited there.

## Not covered yet

- Personal data the merchant types into the question itself goes to the model as written.
- The final answer is not scrubbed. The model never receives contact details, so it can only repeat what the merchant typed.
