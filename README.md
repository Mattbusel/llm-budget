# llm-budget: Agents have loop limits. Give them spending limits.

[![crates.io](https://img.shields.io/crates/v/llm-budget.svg)](https://crates.io/crates/llm-budget)
[![docs.rs](https://img.shields.io/docsrs/llm-budget)](https://docs.rs/llm-budget)
[![CI](https://github.com/Mattbusel/llm-budget/actions/workflows/ci.yml/badge.svg)](https://github.com/Mattbusel/llm-budget/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/Mattbusel/llm-budget/blob/main/LICENSE)

**A budget checked after the call *is a receipt.*** Agent frameworks cap loops and iterations; their guardrails cover prompt injection and toxicity, not money. llm-budget prices each call from a dated, source-cited table, reserves the worst case in dollars before the call, and refuses the call that would not fit, or that it cannot price. Fail closed, on purpose.

| **752** | **Fail-closed** | **agentai** | **0** |
|---|---|---|---|
| [crates.io downloads](https://crates.io/crates/llm-budget) | [unknown, uncached or stale prices refuse the call](https://github.com/Mattbusel/llm-budget) | [an independent agent crate builds on it](https://crates.io/crates/agentai) | [calls it cannot price are let through by default](https://github.com/Mattbusel/llm-budget) |

```sh
cargo add llm-budget
```

Refuses over-cap calls · caps a whole fleet · one kill switch · steps down to a cheaper model when money runs low

**Already done.**

- **It found the framework that saw a fifth of its spend.** In a 9,300-star framework every newer model fell back to a $1/$3 default. [Merged fix.](https://github.com/MervinPraison/PraisonAI/pull/6433)
- **Fail closed.** Unknown model, missing cache price, a price older than 90 days: refused unless you opt out loudly.
- **One kill switch.** Cap a whole fleet of agents and stop every one of them at once; step down to a cheaper model when money runs low.

**Where this goes.**

- **Agents with wallets need budgets.** Built so an autonomous agent can never spend money it was not given.

> **llm-budget Pro:** A shared ledger that enforces one cap across every process, machine and teammate, with leases, settlement and usage reports, over HTTP and MCP. [Get llm-budget Pro](https://budget.tensorust.com) · [Start free](https://budget.tensorust.com/api/checkout?product=budget&plan=free&channel=crate) · [Subscribe](https://budget.tensorust.com/api/checkout?product=budget&plan=pro&channel=crate)

Project site: https://mattbusel.github.io/llm-budget/

## Fail closed, on purpose

A soft limit records the overspend after it has happened. Since 0.10 llm-budget refuses every call it cannot price exactly, by default:

| What other trackers do | What llm-budget does | Loud opt-out (warns on every call) |
|---|---|---|
| Unknown model priced at $0 or a $1/$3 default | `UnknownModel`, call refused | `allow_unpriced()` |
| Cached tokens billed as plain input | `CachePriceMissing` unless the cache rate is listed | `allow_unpriced()` |
| Price table pasted into code, never updated | `StalePrice` once a price is 90 days old | `allow_stale_prices()`, `max_price_age_days(n)` |
| Check spend, make the call, book it after | the call is refused before it is sent | `unsafe_soft_limit()` |
| A budget with no cap | does not build | none |

Prices come from [llm-prices](https://crates.io/crates/llm-prices): every row cites the provider's pricing page and the date it was checked.

## How much would a soft limit have let through?

Point the audit at a JSON-lines log of your calls (`model` plus the provider's `usage` block, and optionally `booked_usd`, what your tracker booked):

```bash
cargo install llm-budget
llm-budget audit calls.jsonl --cap 1
```

```text
Soft limit (checks spend before each call, books after, $0 for unpriced models):
  stopped the run at call 10, after letting 9 calls through
  tracker booked $1.0350; those calls really cost $5.8500
  MONEY PAST THE CAP: $4.8500 (5.85x the cap); real spend crossed $1.00 at call 2, then 7 more calls ran

Hard cap, fail closed (llm-budget default):
  admitted 1 calls, spent $0.6500 of $1.00
```

That log is the [PraisonAI](https://github.com/MervinPraison/PraisonAI/pull/6433) pattern: gpt-5.5 calls booked at a $1/$3 default. The exit status is 2 when money got past the cap, so it can gate CI. `--json` for machines.

## Install

```bash
cargo add llm-budget
cargo add tokio --features macros,rt-multi-thread
```

## Use

```rust
use llm_budget::{AgentBudget, BudgetError, ModelTier};

#[tokio::main]
async fn main() -> Result<(), BudgetError> {
    let agent = AgentBudget::new("researcher", 0.05, ModelTier::Standard, 0.2)?; // $0.05 cap
    agent.charge_model("gpt-4o", 10_000, 500, None, None).await?;               // $0.03, fine
    match agent.charge_model("gpt-4o", 10_000, 500, None, None).await {        // would reach $0.06
        Err(BudgetError::AgentExhausted { spent, limit, .. }) => println!("stopped at ${spent} of ${limit}"),
        other => panic!("the cap should have stopped this call: {other:?}"),
    }
    Ok(())
}
```

[Docs](https://docs.rs/llm-budget) · [crates.io](https://crates.io/crates/llm-budget)

More: [docs/DETAILS.md](https://github.com/Mattbusel/llm-budget/blob/main/docs/DETAILS.md)

Adding it to another project (features, MSRV, stability, the five-line integration): [docs/INTEGRATING.md](https://github.com/Mattbusel/llm-budget/blob/main/docs/INTEGRATING.md)

MIT license, see [LICENSE](https://github.com/Mattbusel/llm-budget/blob/main/LICENSE).

## Enforce one cap across independent workers

A soft audit finding means the old tracker allowed money past the cap. Use the local hard reservation guard for a single process. When separate workers, CI jobs or replicas spend from one organization limit, use the shared ledger. [Start free with three cap rules](https://budget.tensorust.com/api/checkout?product=budget&plan=free&channel=github&context=scope-capacity) or [Pro with 25 cap rules ($29/month)](https://budget.tensorust.com/api/checkout?product=budget&plan=pro&channel=github&context=scope-capacity).

```sh
cargo install llm-budget --features pro
export LLM_BUDGET_PRO_KEY=...
# Save {"caps":{"*":{"usd":100,"period":"month"}}} as caps.json
llm-budget shared configure caps.json
llm-budget shared reserve research/worker-1 0.25
# Store the returned lease ID and call the provider only after reservation succeeds.
llm-budget shared settle <lease-id> 0.12
llm-budget shared usage
```

### Explain a change in monthly spending

The local audit works without a subscription. The shared ledger's `usage` report gives current totals. To see which scopes and models moved the bill, the GitHub source CLI adds `llm-budget shared variance YYYY-MM` with the `pro` feature. Choose a closed UTC month for a full comparison or omit the date for month-to-date versus the entire previous month. Check `ledger_present` before interpreting a drop as savings.

[View the variance report](https://budget.tensorust.com/#variance) with your existing Pro or Team key or [get Pro for $29/month](https://budget.tensorust.com/api/checkout?product=budget&plan=pro&channel=crate&context=variance).

The new `Ledger::reserve` refuses an uncapped scope and any partial grant. Use the returned lease ID to settle from the worker that actually incurred spend. Never settle a reservation as zero unless you know the provider incurred no charge.
