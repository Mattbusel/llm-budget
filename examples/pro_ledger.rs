//! One cap shared by every process: lease from llm-budget Pro, spend under a
//! local AgentBudget, settle.
//!
//! ```sh
//! LLM_BUDGET_PRO_KEY=lbp_live_... cargo run --example pro_ledger --features pro
//! ```

use llm_budget::pro::{Ledger, ProError};
use llm_budget::Usage;

const MODEL: &str = "gpt-4o-mini";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ledger = Ledger::from_env()?;
    let lease = match ledger.lease("examples/pro-ledger", 0.05) {
        Ok(l) => l,
        Err(ProError::Exhausted { binding_scope, .. }) => {
            eprintln!("no budget left under {binding_scope}; not calling the model");
            return Ok(());
        }
        Err(e) => return Err(e.into()),
    };
    println!("granted ${:.4} for {}", lease.granted_usd(), lease.scope());
    let budget = lease.budget()?;
    // Reserve before the call, settle with the provider's usage after it.
    let hold = budget.reserve_for(MODEL, &Usage::new(2_000, 500))?;
    // ... make the provider call here ...
    hold.settle_usage(MODEL, &Usage::new(1_800, 420));
    let settled = lease.settle(&budget)?;
    println!("spent ${:.6}, returned ${:.6}", settled.spent_usd, settled.returned_usd);
    println!("{}", serde_json::to_string_pretty(&ledger.usage()?["caps"])?);
    Ok(())
}
