//! Typed error hierarchy for llm-budget. Every budget operation surfaces
//! a named, matchable error variant, so nothing fails silently.

use crate::model::ModelTier;

/// Every error this crate returns.
#[derive(Debug, thiserror::Error, Clone, PartialEq)]
#[non_exhaustive]
pub enum BudgetError {
    /// The agent has exhausted its per-agent spend limit.
    #[error("Agent '{agent_id}' budget exhausted: spent ${spent:.6}, limit ${limit:.6}")]
    AgentExhausted {
        /// Agent name.
        agent_id: String,
        /// Spent so far, in USD.
        spent: f64,
        /// The cap, in USD.
        limit: f64,
    },

    /// A task-scoped budget envelope has been depleted.
    #[error("Task '{task_id}' budget exhausted: spent ${spent:.6}, limit ${limit:.6}")]
    TaskExhausted {
        /// Task name.
        task_id: String,
        /// Spent so far, in USD.
        spent: f64,
        /// The cap, in USD.
        limit: f64,
    },

    /// A session-scoped budget envelope has been depleted.
    #[error("Session '{session_id}' budget exhausted: spent ${spent:.6}, limit ${limit:.6}")]
    SessionExhausted {
        /// Session name.
        session_id: String,
        /// Spent so far, in USD.
        spent: f64,
        /// The cap, in USD.
        limit: f64,
    },

    /// The fleet-wide budget cap has been reached.
    #[error("Fleet budget exhausted: spent ${spent:.6}, limit ${limit:.6}")]
    FleetExhausted {
        /// Spent so far, in USD.
        spent: f64,
        /// The cap, in USD.
        limit: f64,
    },

    /// The kill switch was triggered; execution must halt.
    #[error("Kill switch activated for agent '{agent_id}': {reason}")]
    KillSwitchActivated {
        /// Agent name.
        agent_id: String,
        /// Why the switch was flipped.
        reason: String,
    },

    /// A model downgrade was required due to budget pressure.
    #[error("Model downgraded from {from:?} to {to:?} due to budget pressure (remaining: ${remaining:.6})")]
    ModelDowngraded {
        /// Tier or agent moved from.
        from: ModelTier,
        /// Tier or agent moved to.
        to: ModelTier,
        /// Budget left, in USD.
        remaining: f64,
    },

    /// No lower-cost model is available for downgrade.
    #[error("No fallback model available from {from:?}; all tiers exhausted")]
    NoFallbackAvailable {
        /// Tier or agent moved from.
        from: ModelTier,
    },

    /// Budget allocation failed: requested amount exceeds available fleet budget.
    #[error("Cannot allocate ${requested:.6} to agent '{agent_id}': only ${available:.6} available in fleet")]
    AllocationFailed {
        /// Agent name.
        agent_id: String,
        /// Amount asked for, in USD.
        requested: f64,
        /// Amount actually available, in USD.
        available: f64,
    },

    /// Reallocation failed because the source agent has insufficient budget.
    #[error("Cannot reallocate ${amount:.6} from '{from}' to '{to}': source has ${available:.6}")]
    ReallocationFailed {
        /// Tier or agent moved from.
        from: String,
        /// Tier or agent moved to.
        to: String,
        /// Amount to move, in USD.
        amount: f64,
        /// Amount actually available, in USD.
        available: f64,
    },

    /// Agent ID not found in the fleet registry.
    #[error("Agent '{0}' not registered in fleet")]
    UnknownAgent(String),

    /// Persistence I/O failure.
    #[error("Budget persistence error: {0}")]
    PersistenceError(String),

    /// Invalid configuration (e.g. negative limit).
    #[error("Invalid budget configuration: {0}")]
    InvalidConfig(String),

    /// The model is not in the price table, so its cost cannot be computed.
    #[error("No price known for model '{0}'; update llm-prices or check the live catalog before reserving. Hourly refresh and price alerts: https://prices.tensorust.com/checkout?plan=pro&channel=sdk-downstream-budget-price&context=price-freshness")]
    UnknownModel(String),

    /// A tokens-per-minute or requests-per-minute limit would be crossed
    /// (feature `ratelimit`).
    #[error("Per-minute rate limit reached: retry in {retry_after_ms} ms")]
    RateLimited {
        /// How long to wait before the call can pass, in milliseconds.
        retry_after_ms: u64,
    },

    /// The tokenizer could not be loaded or used (feature `tokens`).
    #[error("Tokenizer error: {0}")]
    Tokenizer(String),

    /// A child scope would be deeper than the tree allows
    /// ([`AgentBudgetBuilder::max_depth`](crate::AgentBudgetBuilder::max_depth)).
    #[error("Scope '{scope_id}' cannot be created at depth {depth}: the limit is {max_depth}")]
    DepthExceeded {
        /// The child scope that was refused.
        scope_id: String,
        /// The depth it would have had (the root is 0).
        depth: u32,
        /// The deepest scope the tree allows.
        max_depth: u32,
    },

    /// The scope (or one of its ancestors) was settled or dropped, so it
    /// admits no new reservations or charges. Calls already in flight still
    /// settle.
    #[error("Budget scope '{scope_id}' is closed")]
    ScopeClosed {
        /// The closed scope.
        scope_id: String,
    },

    /// The model has no usable price and the agent's
    /// [`UnpricedPolicy`](crate::UnpricedPolicy) says to refuse calls in this
    /// case.
    #[error("Model '{model}' has no usable price ({status}) and the unpriced-model policy denies it; update the bundled prices or check the live catalog if this is a billed API model: https://prices.tensorust.com/checkout?plan=pro&channel=sdk-downstream-budget-price&context=price-freshness")]
    Unpriced {
        /// The model that was asked for.
        model: String,
        /// Why no price was found.
        status: crate::pricing::PriceStatus,
    },

    /// The call read from (`kind` = `"read"`) or wrote to (`"write"`) the
    /// prompt cache, and the model's price lists no rate for that. Cache
    /// tokens are never billed at a guessed rate.
    #[error("Model '{model}' has no cache-{kind} price, and this call has cache-{kind} tokens; refusing to guess. Check updated or live cache rates: https://prices.tensorust.com/checkout?plan=pro&channel=sdk-downstream-budget-price&context=price-freshness")]
    CachePriceMissing {
        /// The model that was asked for.
        model: String,
        /// `"read"` or `"write"`.
        kind: &'static str,
    },

    /// The model's price was last checked against its source longer ago than
    /// the budget allows
    /// ([`AgentBudgetBuilder::max_price_age_days`](crate::AgentBudgetBuilder::max_price_age_days)).
    /// Update the price data (`cargo update -p llm-prices`, or a newer
    /// llm-budget), raise the limit, or opt out loudly with
    /// [`AgentBudgetBuilder::allow_stale_prices`](crate::AgentBudgetBuilder::allow_stale_prices).
    #[error("Price of '{model}' was last checked {checked} ({age_days} days ago), past the {max_age_days}-day limit; stale rates can admit calls that exceed the cap. Update llm-prices (cargo update -p llm-prices) or use the live Pro catalog ($39/month): https://prices.tensorust.com/checkout?plan=pro&channel=sdk-downstream-budget-price&context=price-freshness")]
    StalePrice {
        /// The model that was asked for.
        model: String,
        /// The date the price was last checked (`YYYY-MM-DD`).
        checked: String,
        /// How many days ago that was.
        age_days: i64,
        /// The most the budget allows.
        max_age_days: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_exhausted_display_contains_agent_id() {
        let e = BudgetError::AgentExhausted { agent_id: "agent-42".into(), spent: 1.5, limit: 1.0 };
        assert!(e.to_string().contains("agent-42"));
        assert!(e.to_string().contains("1.5"));
    }

    #[test]
    fn test_task_exhausted_display() {
        let e = BudgetError::TaskExhausted { task_id: "task-7".into(), spent: 0.05, limit: 0.04 };
        assert!(e.to_string().contains("task-7"));
    }

    #[test]
    fn test_session_exhausted_display() {
        let e = BudgetError::SessionExhausted { session_id: "sess-1".into(), spent: 2.0, limit: 1.0 };
        assert!(e.to_string().contains("sess-1"));
    }

    #[test]
    fn test_fleet_exhausted_display() {
        let e = BudgetError::FleetExhausted { spent: 100.0, limit: 99.0 };
        assert!(e.to_string().contains("Fleet"));
    }

    #[test]
    fn test_kill_switch_display() {
        let e = BudgetError::KillSwitchActivated { agent_id: "a1".into(), reason: "hard limit breach".into() };
        assert!(e.to_string().contains("a1"));
        assert!(e.to_string().contains("hard limit breach"));
    }

    #[test]
    fn test_model_downgraded_display() {
        let e = BudgetError::ModelDowngraded { from: ModelTier::Premium, to: ModelTier::Standard, remaining: 0.01 };
        assert!(e.to_string().contains("downgraded"));
    }

    #[test]
    fn test_no_fallback_display() {
        let e = BudgetError::NoFallbackAvailable { from: ModelTier::Economy };
        assert!(e.to_string().contains("Economy"));
    }

    #[test]
    fn test_allocation_failed_display() {
        let e = BudgetError::AllocationFailed { agent_id: "a1".into(), requested: 10.0, available: 5.0 };
        assert!(e.to_string().contains("a1"));
        assert!(e.to_string().contains("10"));
    }

    #[test]
    fn test_reallocation_failed_display() {
        let e = BudgetError::ReallocationFailed { from: "a1".into(), to: "a2".into(), amount: 1.0, available: 0.5 };
        assert!(e.to_string().contains("a1"));
        assert!(e.to_string().contains("a2"));
    }

    #[test]
    fn test_unknown_agent_display() {
        let e = BudgetError::UnknownAgent("ghost-agent".into());
        assert!(e.to_string().contains("ghost-agent"));
    }

    #[test]
    fn test_persistence_error_display() {
        let e = BudgetError::PersistenceError("disk full".into());
        assert!(e.to_string().contains("disk full"));
    }

    #[test]
    fn test_invalid_config_display() {
        let e = BudgetError::InvalidConfig("limit must be positive".into());
        assert!(e.to_string().contains("positive"));
    }

    #[test]
    fn test_budget_error_is_clone() {
        let e = BudgetError::UnknownAgent("x".into());
        let _ = e.clone();
    }

    #[test]
    fn test_budget_error_is_partial_eq() {
        let a = BudgetError::UnknownAgent("x".into());
        let b = BudgetError::UnknownAgent("x".into());
        assert_eq!(a, b);
    }
}
