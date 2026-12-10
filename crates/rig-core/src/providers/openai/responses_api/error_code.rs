//! The machine codes the Responses API, and the ChatGPT (Codex) backend
//! that speaks it, give a failure, typed.
//!
//! ```
//! use rig_core::ProviderResponseError;
//! use rig_core::providers::openai::responses_api::error_code::ErrorCode;
//!
//! let reply = ProviderResponseError::from_body(
//!     r#"{"type":"error","error":{"type":"service_unavailable_error","code":"server_is_overloaded","message":"busy"}}"#,
//! );
//! assert_eq!(ErrorCode::of(&reply), Some(ErrorCode::ServerIsOverloaded));
//! ```

use crate::error::ErrorReport;
use crate::provider_response::ProviderResponseError;

/// A Responses or Codex failure's machine code: what
/// [`ProviderResponseError::machine_code`] reads from the reply (its error's
/// `code`, else its `type`, as the Codex usage limit names itself), or an
/// [`ErrorReport`]'s [`code`](ErrorReport::code). A code this enum does not
/// name is [`Self::Other`], as the provider spells it.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    /// `usage_limit_reached`: the ChatGPT plan's usage limit is spent until
    /// it resets. The Codex backend names it in `error.type`.
    UsageLimitReached,
    /// `server_is_overloaded`: the provider is overloaded.
    ServerIsOverloaded,
    /// `rate_limit_exceeded`: too many requests for now.
    RateLimitExceeded,
    /// `slow_down`: send requests less often.
    SlowDown,
    /// `server_error`: the provider failed.
    ServerError,
    /// `policy_capacity_unavailable`: no capacity to apply the request's
    /// policy now.
    PolicyCapacityUnavailable,
    /// `context_length_exceeded`: the request does not fit the context
    /// window.
    ContextLengthExceeded,
    /// `invalid_prompt`: the provider refused the prompt.
    InvalidPrompt,
    /// `invalid_encrypted_content`: a replayed reasoning item's encrypted
    /// content does not decrypt.
    InvalidEncryptedContent,
    /// `cyber_policy`: refused under the cyber-security policy.
    CyberPolicy,
    /// `bio_policy`: refused under the biology policy.
    BioPolicy,
    /// `misalignment_policy_violation`: refused as a misalignment policy
    /// violation.
    MisalignmentPolicyViolation,
    /// `content_policy_violation`: refused under the content policy.
    ContentPolicyViolation,
    /// `usage_not_included`: the plan does not include this use.
    UsageNotIncluded,
    /// `insufficient_quota`: the account's quota is spent.
    InsufficientQuota,
    /// `credit_balance_exhausted`: the account's credits are spent.
    CreditBalanceExhausted,
    /// `organization_usage_limit_exceeded`: the organization's usage limit
    /// is spent.
    OrganizationUsageLimitExceeded,
    /// `quota_exceeded`: a quota is exceeded.
    QuotaExceeded,
    /// `billing_hard_limit_reached`: the billing hard limit is reached.
    BillingHardLimitReached,
    /// Another code, as the provider spells it.
    Other(String),
}

impl ErrorCode {
    /// The code `code` names, as the wire spells it.
    pub fn from_wire(code: &str) -> Self {
        match code {
            "usage_limit_reached" => Self::UsageLimitReached,
            "server_is_overloaded" => Self::ServerIsOverloaded,
            "rate_limit_exceeded" => Self::RateLimitExceeded,
            "slow_down" => Self::SlowDown,
            "server_error" => Self::ServerError,
            "policy_capacity_unavailable" => Self::PolicyCapacityUnavailable,
            "context_length_exceeded" => Self::ContextLengthExceeded,
            "invalid_prompt" => Self::InvalidPrompt,
            "invalid_encrypted_content" => Self::InvalidEncryptedContent,
            "cyber_policy" => Self::CyberPolicy,
            "bio_policy" => Self::BioPolicy,
            "misalignment_policy_violation" => Self::MisalignmentPolicyViolation,
            "content_policy_violation" => Self::ContentPolicyViolation,
            "usage_not_included" => Self::UsageNotIncluded,
            "insufficient_quota" => Self::InsufficientQuota,
            "credit_balance_exhausted" => Self::CreditBalanceExhausted,
            "organization_usage_limit_exceeded" => Self::OrganizationUsageLimitExceeded,
            "quota_exceeded" => Self::QuotaExceeded,
            "billing_hard_limit_reached" => Self::BillingHardLimitReached,
            other => Self::Other(other.to_owned()),
        }
    }

    /// The code as the wire spells it.
    pub fn as_str(&self) -> &str {
        match self {
            Self::UsageLimitReached => "usage_limit_reached",
            Self::ServerIsOverloaded => "server_is_overloaded",
            Self::RateLimitExceeded => "rate_limit_exceeded",
            Self::SlowDown => "slow_down",
            Self::ServerError => "server_error",
            Self::PolicyCapacityUnavailable => "policy_capacity_unavailable",
            Self::ContextLengthExceeded => "context_length_exceeded",
            Self::InvalidPrompt => "invalid_prompt",
            Self::InvalidEncryptedContent => "invalid_encrypted_content",
            Self::CyberPolicy => "cyber_policy",
            Self::BioPolicy => "bio_policy",
            Self::MisalignmentPolicyViolation => "misalignment_policy_violation",
            Self::ContentPolicyViolation => "content_policy_violation",
            Self::UsageNotIncluded => "usage_not_included",
            Self::InsufficientQuota => "insufficient_quota",
            Self::CreditBalanceExhausted => "credit_balance_exhausted",
            Self::OrganizationUsageLimitExceeded => "organization_usage_limit_exceeded",
            Self::QuotaExceeded => "quota_exceeded",
            Self::BillingHardLimitReached => "billing_hard_limit_reached",
            Self::Other(code) => code,
        }
    }

    /// The code of `reply`, as [`ProviderResponseError::machine_code`] reads
    /// it; `None` when the reply names none.
    pub fn of(reply: &ProviderResponseError) -> Option<Self> {
        reply.machine_code().as_deref().map(Self::from_wire)
    }

    /// The code `report` carries; `None` when it carries none.
    pub fn of_report(report: &ErrorReport) -> Option<Self> {
        report.code.as_deref().map(Self::from_wire)
    }

    /// Whether the provider refused the content: one of the policy codes.
    pub fn is_content_refusal(&self) -> bool {
        matches!(
            self,
            Self::CyberPolicy
                | Self::BioPolicy
                | Self::MisalignmentPolicyViolation
                | Self::ContentPolicyViolation
        )
    }
}

impl std::fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests;
