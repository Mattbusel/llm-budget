//! Shared caps across processes, machines and teams with
//! [llm-budget Pro](https://budget.tensorust.com) (feature `pro`).
//!
//! An [`AgentBudget`] caps what one process spends. When many processes spend
//! from one budget (replicas, workers, CI jobs, laptops), each process leases a
//! slice from the hosted ledger before it spends, runs its calls under an
//! ordinary [`AgentBudget`] capped at the slice, and settles what it actually
//! spent. A lease is reserved against every capped scope above it at once, so
//! parallel processes can never be admitted for more than any cap has left, and
//! provider calls still go straight to the provider: the ledger never sees
//! prompts or provider keys.
//!
//! ```no_run
//! use llm_budget::pro::Ledger;
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let ledger = Ledger::from_env()?; // LLM_BUDGET_PRO_KEY
//! let lease = ledger.lease("research/agent-7", 2.0)?; // up to $2 if every cap above has it
//! let budget = lease.budget()?; // an AgentBudget capped at what was granted
//! // ... budget.reserve_for(...) / settle_usage(...) around each call, as usual ...
//! let settled = lease.settle(&budget)?; // books the spend, returns the rest
//! println!("returned ${:.4}", settled.returned_usd);
//! # Ok(()) }
//! ```
//!
//! Scopes are `/`-separated paths (`"research"`, `"research/agent-7"`,
//! `"prod/chat/key-3"`); a cap on a scope covers everything under it and `"*"`
//! is the whole organisation. Set caps, alert thresholds and webhooks with
//! [`Ledger::set_caps`]; read spend, outstanding leases, month-end forecasts and
//! spend by model with [`Ledger::usage`]. A lease that is never settled (a
//! crashed process) is booked at its full amount when it expires, so lost
//! processes cannot leak spend past a cap.
//!
//! Keys and plans: <https://budget.tensorust.com/api/checkout?product=budget&plan=free&channel=crate>.

use crate::{AgentBudget, BudgetError};
use serde_json::{json, Value};
use std::time::Duration;

/// Default service address.
pub const DEFAULT_URL: &str = "https://budget.tensorust.com";
/// Environment variable read by [`Ledger::from_env`].
pub const KEY_ENV: &str = "LLM_BUDGET_PRO_KEY";
/// Where keys come from.
pub const PRICING_URL: &str =
    "https://budget.tensorust.com/api/checkout?product=budget&plan=free&channel=crate&context=scope-capacity";
/// The first paid plan for additional shared cap rules and alerts.
pub const UPGRADE_URL: &str =
    "https://budget.tensorust.com/api/checkout?product=budget&plan=pro&channel=crate&context=scope-capacity";

/// Errors from the hosted ledger.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ProError {
    /// A cap has nothing (or less than the minimum asked for) left this month.
    #[error("budget exhausted at scope {binding_scope} (requested ${requested_usd:.4} for {scope})")]
    Exhausted {
        /// The scope the lease was for.
        scope: String,
        /// The capped scope that refused it.
        binding_scope: String,
        /// What was asked for, in USD.
        requested_usd: f64,
    },
    /// The service answered with an error.
    #[error("llm-budget Pro: HTTP {status}: {message}")]
    Http {
        /// HTTP status.
        status: u16,
        /// The service's error message.
        message: String,
    },
    /// The request did not reach the service or the reply was unreadable.
    #[error("llm-budget Pro: {0}")]
    Transport(String),
    /// Missing or malformed key or URL.
    #[error("llm-budget Pro: {0}")]
    Config(String),
    /// Building the local budget for a lease failed.
    #[error(transparent)]
    Budget(#[from] BudgetError),
}

/// A client for the hosted ledger. Cheap to clone; share one per process.
#[derive(Clone)]
pub struct Ledger {
    base: String,
    key: String,
    agent: ureq::Agent,
}

impl std::fmt::Debug for Ledger {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Ledger").field("base", &self.base).finish_non_exhaustive()
    }
}

/// Options for [`Ledger::lease_with`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LeaseOptions {
    /// Refuse the lease unless at least this much (USD) can be granted. Default: any amount.
    pub min_usd: Option<f64>,
    /// How long the lease lives before it is booked in full (10 s to 24 h). Default 15 minutes.
    pub ttl: Option<Duration>,
}

impl Ledger {
    /// A client for `key` against the default service.
    ///
    /// # Errors
    /// [`ProError::Config`] when the key is not an llm-budget Pro key.
    pub fn new(key: impl Into<String>) -> Result<Self, ProError> {
        Self::with_url(key, DEFAULT_URL)
    }

    /// A client for `key` against `base`.
    ///
    /// # Errors
    /// [`ProError::Config`] when the key is not an llm-budget Pro key.
    pub fn with_url(key: impl Into<String>, base: &str) -> Result<Self, ProError> {
        let key = key.into();
        if !key.starts_with("lbp_") {
            return Err(ProError::Config(format!(
                "an llm-budget Pro key starts with lbp_live_ (get one at {PRICING_URL})"
            )));
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(30)))
            .user_agent(concat!("llm-budget/", env!("CARGO_PKG_VERSION")))
            .build()
            .into();
        Ok(Self { base: base.trim_end_matches('/').to_string(), key, agent })
    }

    /// Reads the key from `LLM_BUDGET_PRO_KEY` (and the URL from `LLM_BUDGET_PRO_URL`).
    ///
    /// # Errors
    /// [`ProError::Config`] when the variable is unset or not a Pro key.
    pub fn from_env() -> Result<Self, ProError> {
        let key = std::env::var(KEY_ENV).ok().filter(|k| !k.trim().is_empty()).ok_or_else(|| {
            ProError::Config(format!("{KEY_ENV} is not set. Local budgets cannot see concurrent worker reservations; shared ledger leases enforce a single cap across processes and return unused funds. Start free with 3 cap rules: {PRICING_URL}. Pro ($29/month, 25 cap rules): {UPGRADE_URL}"))
        })?;
        let url = std::env::var("LLM_BUDGET_PRO_URL").unwrap_or_else(|_| DEFAULT_URL.to_string());
        Self::with_url(key.trim(), &url)
    }

    fn call(&self, method: &str, path: &str, body: Option<&Value>) -> Result<(u16, Value), ProError> {
        let url = format!("{}{}", self.base, path);
        let auth = format!("Bearer {}", self.key);
        let res = match method {
            "GET" => self.agent.get(&url).header("Authorization", &auth).call(),
            "PUT" => self
                .agent
                .put(&url)
                .header("Authorization", &auth)
                .content_type("application/json")
                .send(body.unwrap_or(&Value::Null).to_string()),
            _ => self
                .agent
                .post(&url)
                .header("Authorization", &auth)
                .content_type("application/json")
                .send(body.unwrap_or(&Value::Null).to_string()),
        };
        let mut resp = res.map_err(|e| ProError::Transport(format!("{method} {url}: {e}")))?;
        let status = resp.status().as_u16();
        let text = resp.body_mut().read_to_string().map_err(|e| ProError::Transport(e.to_string()))?;
        let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
        Ok((status, v))
    }

    fn ok(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value, ProError> {
        let (status, v) = self.call(method, path, body)?;
        if (200..300).contains(&status) {
            Ok(v)
        } else {
            Err(http_error(status, &v))
        }
    }

    /// Leases up to `usd` for `scope`: whatever every capped scope above it has
    /// left, at most `usd`.
    ///
    /// # Errors
    /// [`ProError::Exhausted`] when a cap has nothing left; transport and HTTP errors.
    pub fn lease(&self, scope: &str, usd: f64) -> Result<Lease, ProError> {
        self.lease_with(scope, usd, LeaseOptions::default())
    }

    /// [`lease`](Self::lease) with a minimum grant and a lifetime.
    ///
    /// # Errors
    /// As [`lease`](Self::lease).
    pub fn lease_with(&self, scope: &str, usd: f64, opts: LeaseOptions) -> Result<Lease, ProError> {
        self.lease_request(scope, usd, opts, false)
    }

    /// Reserve the full estimated cost before an independent worker makes a call.
    /// Refuses uncapped scopes and partial grants. Round up to the ledger's micro-dollar
    /// resolution so the reservation never falls below the requested amount.
    pub fn reserve(&self, scope: &str, usd: f64, ttl: Option<Duration>) -> Result<Lease, ProError> {
        if !usd.is_finite() || usd <= 0.0 || usd > 100_000.0 {
            return Err(ProError::Config("reservation must be a positive amount up to $100,000".into()));
        }
        if ttl.is_some_and(|t| !(10..=86_400).contains(&t.as_secs())) {
            return Err(ProError::Config("reservation lifetime must be 10 to 86400 seconds".into()));
        }
        let amount = (usd * 1_000_000.0).ceil() / 1_000_000.0;
        let lease = self.lease_request(scope, amount, LeaseOptions { min_usd: Some(amount), ttl }, true)?;
        if lease.granted_usd() < amount {
            return Err(ProError::Transport("ledger returned less than the required reservation; do not spend".into()));
        }
        Ok(lease)
    }

    fn lease_request(&self, scope: &str, usd: f64, opts: LeaseOptions, require_cap: bool) -> Result<Lease, ProError> {
        let mut body = json!({ "scope": scope, "usd": usd });
        if require_cap {
            body["require_cap"] = json!(true);
        }
        if let Some(m) = opts.min_usd {
            body["min_usd"] = json!(m);
        }
        if let Some(t) = opts.ttl {
            body["ttl_seconds"] = json!(t.as_secs());
        }
        let (status, v) = self.call("POST", "/api/budget/lease", Some(&body))?;
        if status == 402 && v.get("binding_scope").is_some() {
            return Err(ProError::Exhausted {
                scope: scope.to_string(),
                binding_scope: v["binding_scope"].as_str().unwrap_or("*").to_string(),
                requested_usd: usd,
            });
        }
        if !(200..300).contains(&status) {
            return Err(http_error(status, &v));
        }
        let id = v["lease"].as_str().unwrap_or_default().to_string();
        let granted = v["granted_usd"].as_f64().unwrap_or(0.0);
        if id.is_empty() || granted <= 0.0 {
            return Err(ProError::Transport("lease reply without a lease".into()));
        }
        Ok(Lease {
            ledger: self.clone(),
            id,
            scope: scope.to_string(),
            granted_usd: granted,
            expires_at: v["expires"].as_str().map(str::to_string),
        })
    }

    /// Inspect remaining shared capacity without reserving any money.
    pub fn check(&self, scope: &str) -> Result<Value, ProError> {
        self.ok("GET", &format!("/api/budget/check?scope={}", Self::encode_query(scope)), None)
    }

    fn encode_query(value: &str) -> String {
        let mut encoded = String::new();
        use std::fmt::Write as _;
        for b in value.bytes() {
            if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
                encoded.push(char::from(b));
            } else {
                let _ = write!(encoded, "%{b:02X}");
            }
        }
        encoded
    }

    /// Settle a reservation by its ID, e.g. from a separate process or CI stage.
    /// Keep the ID for a retry if the request fails.
    pub fn settle_reservation(&self, id: &str, spent_usd: f64, model: Option<&str>) -> Result<Settled, ProError> {
        if id.is_empty() || !spent_usd.is_finite() || spent_usd < 0.0 {
            return Err(ProError::Config("settlement requires a lease ID and non-negative finite spend".into()));
        }
        let mut body = json!({ "lease": id, "spent_usd": spent_usd });
        if let Some(m) = model {
            body["model"] = json!(m);
        }
        let v = self.ok("POST", "/api/budget/settle", Some(&body))?;
        Ok(Settled {
            spent_usd: v["spent_usd"].as_f64().unwrap_or(spent_usd),
            returned_usd: v["returned_usd"].as_f64().unwrap_or(0.0),
            overrun_usd: v["overrun_usd"].as_f64().unwrap_or(0.0),
        })
    }

    /// Books spend that had no lease (for example from a provider invoice or a
    /// call made outside your code). It is always booked, even past a cap.
    ///
    /// # Errors
    /// Transport and HTTP errors.
    pub fn record(&self, scope: &str, usd: f64, model: Option<&str>) -> Result<(), ProError> {
        let mut body = json!({ "scope": scope, "usd": usd });
        if let Some(m) = model {
            body["model"] = json!(m);
        }
        self.ok("POST", "/api/budget/record", Some(&body)).map(|_| ())
    }

    /// Sets caps (USD per calendar month, UTC), alert thresholds and webhooks, e.g.
    /// `json!({"caps": {"*": {"usd_month": 2000}, "research": {"usd_month": 300, "alert_at": [0.5, 0.9, 1]}}, "webhooks": ["https://hooks.slack.com/..."]})`.
    /// A `null` cap removes it.
    ///
    /// # Errors
    /// Transport and HTTP errors (403 when the plan's scope or webhook limit is reached).
    pub fn set_caps(&self, config: &Value) -> Result<Value, ProError> {
        self.ok("PUT", "/api/budget/config", Some(config))
    }

    /// Compare a UTC month (YYYY-MM, current when omitted) with the preceding
    /// month, ranked by changes in scope, model and tag spend. Requires Pro or Team.
    ///
    /// # Errors
    /// Transport and HTTP errors, including unavailable plans or invalid months.
    pub fn variance(&self, month: Option<&str>) -> Result<Value, ProError> {
        let mut path = String::from("/api/budget/usage?view=variance");
        if let Some(value) = month {
            path.push_str("&month=");
            path.push_str(&Self::encode_query(value));
        }
        self.ok("GET", &path, None)
    }

    /// This month's caps, spend, outstanding leases, month-end forecasts, days to
    /// cap and spend by model.
    ///
    /// # Errors
    /// Transport and HTTP errors.
    pub fn usage(&self) -> Result<Value, ProError> {
        self.ok("GET", "/api/budget/usage", None)
    }
}

fn http_error(status: u16, v: &Value) -> ProError {
    ProError::Http { status, message: v.get("error").and_then(Value::as_str).unwrap_or("request failed").to_string() }
}

/// Money leased from the hosted ledger. Settle it when done; a lease that is
/// dropped without settling is booked at its full amount when it expires.
#[derive(Debug)]
#[must_use = "settle the lease, or the full amount is booked when it expires"]
pub struct Lease {
    ledger: Ledger,
    id: String,
    scope: String,
    granted_usd: f64,
    expires_at: Option<String>,
}

/// The result of settling a lease.
#[derive(Debug, Clone, PartialEq)]
pub struct Settled {
    /// Booked on the ledger, in USD.
    pub spent_usd: f64,
    /// Given back to the caps, in USD.
    pub returned_usd: f64,
    /// Spent beyond the grant, in USD (0 when the local budget enforced it).
    pub overrun_usd: f64,
}

impl Lease {
    /// The lease id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The scope the lease is for.
    pub fn scope(&self) -> &str {
        &self.scope
    }

    /// What the ledger granted, in USD (at most what was asked for).
    pub fn granted_usd(&self) -> f64 {
        self.granted_usd
    }

    /// Lease expiry from the server, if reported.
    pub fn expires_at(&self) -> Option<&str> {
        self.expires_at.as_deref()
    }

    /// An [`AgentBudget`] named after the scope and capped at the grant, with the
    /// crate's defaults (fail closed on unknown models and stale prices).
    ///
    /// # Errors
    /// [`ProError::Budget`] if the budget cannot be built.
    pub fn budget(&self) -> Result<AgentBudget, ProError> {
        Ok(AgentBudget::builder(self.scope.clone(), self.granted_usd).build()?)
    }

    /// Settles with what `budget` has spent.
    ///
    /// # Errors
    /// Transport and HTTP errors (404 if the lease already expired and was booked in full).
    pub fn settle(self, budget: &AgentBudget) -> Result<Settled, ProError> {
        self.settle_usd(budget.spent_usd(), None)
    }

    /// Settles with a dollar amount you counted yourself, optionally naming the model.
    ///
    /// # Errors
    /// As [`settle`](Self::settle).
    pub fn settle_usd(self, spent_usd: f64, model: Option<&str>) -> Result<Settled, ProError> {
        self.ledger.settle_reservation(&self.id, spent_usd.max(0.0), model)
    }
}

#[cfg(test)]
#[allow(clippy::panic, clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    /// A one-thread HTTP server that answers each request from `replies` in order
    /// and records the request lines and bodies.
    fn serve(replies: Vec<(u16, &'static str)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap_or_else(|e| panic!("{e}"));
        let addr = format!("http://{}", l.local_addr().unwrap_or_else(|e| panic!("{e}")));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        std::thread::spawn(move || {
            for (status, body) in replies {
                let Ok((mut s, _)) = l.accept() else { return };
                let mut r = BufReader::new(s.try_clone().unwrap_or_else(|e| panic!("{e}")));
                let mut line = String::new();
                let _ = r.read_line(&mut line);
                let mut len = 0usize;
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                        break;
                    }
                    if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut b = vec![0; len];
                let _ = r.read_exact(&mut b);
                if let Ok(mut g) = seen2.lock() {
                    g.push(format!("{} {}", line.trim(), String::from_utf8_lossy(&b)));
                }
                let _ = write!(s, "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
            }
        });
        (addr, seen)
    }

    #[test]
    fn lease_budget_settle_round_trip() -> Result<(), ProError> {
        let (url, seen) = serve(vec![
            (200, r#"{"ok":true,"lease":"ls_1","scope":"research/a","granted_usd":1.5,"requested_usd":2}"#),
            (200, r#"{"ok":true,"lease":"ls_1","spent_usd":0,"returned_usd":1.5,"overrun_usd":0}"#),
        ]);
        let ledger = Ledger::with_url("lbp_live_x", &url)?;
        let lease = ledger.lease("research/a", 2.0)?;
        assert_eq!(lease.granted_usd(), 1.5);
        let budget = lease.budget()?;
        assert_eq!(budget.limit_usd(), 1.5);
        let s = lease.settle(&budget)?;
        assert_eq!(s.returned_usd, 1.5);
        let seen = seen.lock().map_err(|e| ProError::Transport(e.to_string()))?;
        assert!(seen[0].starts_with("POST /api/budget/lease") && seen[0].contains(r#""scope":"research/a""#));
        assert!(seen[1].starts_with("POST /api/budget/settle") && seen[1].contains(r#""lease":"ls_1""#));
        Ok(())
    }

    #[test]
    fn exhausted_is_a_typed_error() -> Result<(), ProError> {
        let (url, _) = serve(vec![(
            402,
            r#"{"ok":false,"granted_usd":0,"binding_scope":"research","error":"budget exhausted at scope research"}"#,
        )]);
        let ledger = Ledger::with_url("lbp_live_x", &url)?;
        match ledger.lease("research/a", 1.0) {
            Err(ProError::Exhausted { binding_scope, .. }) => assert_eq!(binding_scope, "research"),
            other => panic!("expected Exhausted, got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn reserve_requests_full_amount_and_requires_a_shared_cap() -> Result<(), ProError> {
        let (url, seen) = serve(vec![
            (200, r#"{"ok":true,"lease":"ls_2","granted_usd":0.123457,"expires":"2026-12-19T12:01:00Z"}"#),
            (200, r#"{"ok":true,"spent_usd":0.1,"returned_usd":0.023457,"overrun_usd":0}"#),
        ]);
        let ledger = Ledger::with_url("lbp_live_x", &url)?;
        let lease = ledger.reserve("research/a", 0.1234561, Some(Duration::from_secs(60)))?;
        assert_eq!(lease.granted_usd(), 0.123457);
        assert!(lease.expires_at().is_some());
        ledger.settle_reservation(lease.id(), 0.1, None)?;
        let seen = seen.lock().map_err(|e| ProError::Transport(e.to_string()))?;
        assert!(seen[0].contains(r#""require_cap":true"#));
        assert!(seen[0].contains(r#""min_usd":0.123457"#));
        assert!(seen[1].contains(r#""lease":"ls_2""#));
        Ok(())
    }

    #[test]
    fn rejects_other_keys() {
        assert!(matches!(Ledger::new("sap_live_x"), Err(ProError::Config(_))));
    }
}
