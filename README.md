# Merchant Ops Agent

[![CI](https://github.com/ShashankaP06/merchant-ops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ShashankaP06/merchant-ops-agent/actions/workflows/ci.yml)

**The customer problem:** a merchant loses revenue to failed payments, but their data is a mess. Two legacy order systems, duplicate customers, amounts stored as free text and inconsistent status codes mean nobody can answer *"how much are we losing, why, and which customers should we contact?"*

**What this builds:** a read-only **MCP connector** into the merchant's system, plus an AI agent that triages failed payments and drafts recovery actions, with **human approval before anything is sent**.

> 🚧 Work in progress, built in public as a Forward Deployed Engineering portfolio project.

## Status

| Week | Milestone | Status |
|---|---|---|
| 1 | Messy "customer" DB · read-only MCP server · LLM provider fallback · CI | ✅ |
| 2 | Tool-calling agent (failed-payment triage) | ⏳ |
| 3 | Human-in-the-loop approval for write actions | ⏳ |
| 4 | Golden-set evals gated in CI · tracing | ⏳ |
| 5 | TypeScript ops console · demo video · case study | ⏳ |

## Architecture (so far)

```mermaid
flowchart LR
    DB[(Messy merchant DB<br/>SQLite, read-only)] --> T[tools.py<br/>normalisation layer]
    T --> MCP[MCP server<br/>4 read-only tools]
    MCP --> C[Any MCP client<br/>Claude · Cursor · our agent]
    A[Agent] --> P[providers.py]
    P -->|1| G[Groq]
    P -->|2 fallback| GM[Gemini]
    P -->|3 fallback| O[Local Ollama]
```

## What's messy in the "customer" data (on purpose)

| Mess | Example | Handled by |
|---|---|---|
| Two order-ID formats | `ORD-1001` vs `ord_1001` | `normalize_order_id` |
| Amounts as text | `₹1,299.00`, `1299`, `1299.5 INR` | `normalize_amount` |
| Status variants | `FAILED`, `Failed `, `declined` | `normalize_status` |
| Reason variants | `insufficient funds`, `INSUFFICIENT_FUNDS` | `normalize_reason` |
| Mixed date formats | ISO, `DD/MM/YYYY HH:MM`, epoch | `normalize_datetime` |
| Duplicate customers | `Asha Rao` / `ASHA RAO` | `get_customer` merge |

## MCP tools

| Tool | Purpose |
|---|---|
| `get_failed_payments` | Orders whose latest attempt failed, newest first, paginated (max 50) |
| `get_order` | One order and its full payment-attempt history (either ID format) |
| `get_customer` | Customer profile with duplicate records merged |
| `summarize_failures` | Failed-order count and INR value by reason |

`summarize_failures` called from the [MCP Inspector](https://github.com/modelcontextprotocol/inspector): 19 failed orders worth ₹18,463, with bank timeouts the top reason by value.

![MCP Inspector calling summarize_failures](docs/mcp-inspector-summarize-failures.png)

## Design decisions

- **Least privilege:** the DB is opened with `mode=ro`, so writes are impossible by construction, and a test proves it.
- **Provider fallback:** Groq → Gemini → local Ollama, with retry and exponential backoff on 429/5xx. Free tiers rate-limit, and some customers require on-prem inference.
- **No SDK lock-in:** all three providers speak the OpenAI-compatible API, so the client is standard-library only.
- **Normalise at the connector:** the agent never sees raw mess, which keeps prompts simple and evals stable.

## Run it

```bash
pip install -e ".[dev]"
python -m merchant_ops.seed_db      # creates data/merchant.db
pytest -v                           # 45 tests
python -m merchant_ops.mcp_server   # MCP server over stdio
```

Or open in **GitHub Codespaces** (Code → Codespaces → Create), which installs everything automatically.

Copy `.env.example` to `.env` and add free API keys from [Groq](https://console.groq.com) and [Google AI Studio](https://aistudio.google.com).

### Connect to Claude Desktop

```json
{
  "mcpServers": {
    "merchant-ops": {
      "command": "python",
      "args": ["-m", "merchant_ops.mcp_server"],
      "cwd": "/path/to/merchant-ops-agent"
    }
  }
}
```
