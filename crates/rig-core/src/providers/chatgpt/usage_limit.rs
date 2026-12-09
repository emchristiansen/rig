//! The ChatGPT (Codex) backend's usage limit, typed: when a spent plan's
//! limit resets, from the refusal's body (`resets_in_seconds`, `resets_at`,
//! `limit_window_minutes`) and its `x-codex-*` headers.
//!
//! ```
//! use rig_core::ProviderResponseError;
//! use rig_core::providers::chatgpt::usage_limit::UsageLimit;
//! use std::time::{Duration, UNIX_EPOCH};
//!
//! let refusal = ProviderResponseError::new(
//!     http::StatusCode::TOO_MANY_REQUESTS,
//!     r#"{"error":{"type":"usage_limit_reached","resets_in_seconds":3600}}"#,
//! );
//! let limit = UsageLimit::of(&refusal).expect("a usage limit");
//! assert_eq!(limit.reset_wait(UNIX_EPOCH), Some(Duration::from_secs(3600)));
//! ```

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::Value;

use crate::provider_response::ProviderResponseError;
use crate::providers::openai::responses_api::error_code::ErrorCode;

/// The header that says which limit a refusal reached.
const REACHED_TYPE: &str = "x-codex-rate-limit-reached-type";

/// A spent usage limit, as the refusal states it. Every field the refusal
/// leaves out, or gives empty, is `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsageLimit {
    /// The body's `resets_in_seconds`: how long after the refusal the limit
    /// resets.
    pub resets_in: Option<Duration>,
    /// The body's `resets_at`, in Unix seconds: when the limit resets.
    pub resets_at: Option<SystemTime>,
    /// The body's `limit_window_minutes`: the window the limit counts over.
    pub limit_window: Option<Duration>,
    /// The body's `plan_type`, such as `pro`.
    pub plan_type: Option<String>,
    /// The `x-codex-rate-limit-reached-type` header: which limit was reached.
    pub reached: Option<LimitReachedType>,
    /// The `x-codex-primary-*` headers: the plan's main window.
    pub primary: Option<UsageWindow>,
    /// The `x-codex-secondary-*` headers: its second window.
    pub secondary: Option<UsageWindow>,
}

/// One usage window, as the `x-codex-primary-*` or `x-codex-secondary-*`
/// headers state it.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UsageWindow {
    /// `*-used-percent`: how much of the window is used.
    pub used_percent: Option<f64>,
    /// `*-window-minutes`: the window's length.
    pub window: Option<Duration>,
    /// `*-reset-after-seconds`: how long until the window resets.
    pub reset_after: Option<Duration>,
    /// `*-reset-at`, in Unix seconds: when the window resets.
    pub reset_at: Option<SystemTime>,
}

/// Which limit a refusal reached, from `x-codex-rate-limit-reached-type`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LimitReachedType {
    /// `workspace_owner_credits_depleted`.
    WorkspaceOwnerCreditsDepleted,
    /// `workspace_member_credits_depleted`.
    WorkspaceMemberCreditsDepleted,
    /// `workspace_owner_usage_limit_reached`.
    WorkspaceOwnerUsageLimitReached,
    /// `workspace_member_usage_limit_reached`.
    WorkspaceMemberUsageLimitReached,
    /// Another value, as the backend spells it.
    Other(String),
}

impl LimitReachedType {
    /// The limit `value` names, as the header spells it.
    pub fn from_wire(value: &str) -> Self {
        match value {
            "workspace_owner_credits_depleted" => Self::WorkspaceOwnerCreditsDepleted,
            "workspace_member_credits_depleted" => Self::WorkspaceMemberCreditsDepleted,
            "workspace_owner_usage_limit_reached" => Self::WorkspaceOwnerUsageLimitReached,
            "workspace_member_usage_limit_reached" => Self::WorkspaceMemberUsageLimitReached,
            other => Self::Other(other.to_owned()),
        }
    }

    /// The limit as the header spells it.
    pub fn as_str(&self) -> &str {
        match self {
            Self::WorkspaceOwnerCreditsDepleted => "workspace_owner_credits_depleted",
            Self::WorkspaceMemberCreditsDepleted => "workspace_member_credits_depleted",
            Self::WorkspaceOwnerUsageLimitReached => "workspace_owner_usage_limit_reached",
            Self::WorkspaceMemberUsageLimitReached => "workspace_member_usage_limit_reached",
            Self::Other(value) => value,
        }
    }
}

impl UsageLimit {
    /// The usage limit `reply` states, when its code is
    /// [`ErrorCode::UsageLimitReached`]; `None` for any other reply.
    pub fn of(reply: &ProviderResponseError) -> Option<Self> {
        if ErrorCode::of(reply) != Some(ErrorCode::UsageLimitReached) {
            return None;
        }
        let doc: Option<Value> = serde_json::from_str(&reply.body).ok();
        let error = doc.as_ref().and_then(|doc| {
            ["/error", "/response/error"]
                .iter()
                .find_map(|pointer| doc.pointer(pointer).filter(|error| error.is_object()))
        });
        let field = |name: &str| error.and_then(|error| error.get(name));
        let count = |name: &str| field(name).and_then(count);
        let header = |name: &str| {
            reply
                .headers
                .as_ref()
                .and_then(|headers| headers.get(name))
                .and_then(|value| value.to_str().ok())
                .map(str::trim)
                .filter(|value| !value.is_empty())
        };
        Some(Self {
            resets_in: count("resets_in_seconds").map(Duration::from_secs),
            resets_at: count("resets_at").map(unix),
            limit_window: count("limit_window_minutes").map(minutes),
            plan_type: field("plan_type")
                .and_then(Value::as_str)
                .filter(|plan| !plan.is_empty())
                .map(str::to_owned),
            reached: header(REACHED_TYPE).map(LimitReachedType::from_wire),
            primary: UsageWindow::of("primary", header),
            secondary: UsageWindow::of("secondary", header),
        })
    }

    /// How long after `now` the limit resets: the body's `resets_at`, else
    /// its `resets_in_seconds` (counted from the refusal, taken as `now`),
    /// else the primary window's `reset-at`, else its `reset-after-seconds`.
    /// `None` when the refusal names no reset.
    pub fn reset_wait(&self, now: SystemTime) -> Option<Duration> {
        let until = |at: SystemTime| at.duration_since(now).unwrap_or_default();
        let primary = self.primary.as_ref();
        self.resets_at
            .map(until)
            .or(self.resets_in)
            .or_else(|| primary.and_then(|window| window.reset_at).map(until))
            .or_else(|| primary.and_then(|window| window.reset_after))
    }
}

impl UsageWindow {
    /// The window the `x-codex-{which}-*` headers `header` reads state;
    /// `None` when none of them is present.
    fn of<'a>(which: &str, header: impl Fn(&str) -> Option<&'a str>) -> Option<Self> {
        let value = |suffix: &str| header(&format!("x-codex-{which}-{suffix}"));
        let number = |suffix: &str| value(suffix).and_then(|value| value.parse::<u64>().ok());
        let window = Self {
            used_percent: value("used-percent").and_then(|value| value.parse::<f64>().ok()),
            window: number("window-minutes").map(minutes),
            reset_after: number("reset-after-seconds").map(Duration::from_secs),
            reset_at: number("reset-at").map(unix),
        };
        (window != Self::default()).then_some(window)
    }
}

/// A count a body states as a number or a numeric string.
fn count(value: &Value) -> Option<u64> {
    match value {
        Value::Number(number) => number.as_u64(),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

fn unix(seconds: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_secs(seconds)
}

fn minutes(minutes: u64) -> Duration {
    Duration::from_secs(minutes.saturating_mul(60))
}

#[cfg(test)]
mod tests;
