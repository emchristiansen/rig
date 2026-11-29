//! The Codex backend's real failures read as their typed codes, and keep
//! their retry verdicts.

use super::*;
use crate::provider_response::ProviderResponseError;
use http::StatusCode;

/// A stream `error` event the Codex backend sent for a prompt too large for
/// the context window.
const SAVED_PROMPT_TOO_LARGE: &str = r#"{"type":"error","sequence_number":3,"error":{"message":"Your input exceeds the context window of this model. Please adjust your input and try again.","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#;

/// A stream `error` event the Codex backend sent on 2026-11-18 when
/// overloaded, its wait in the body's own `headers`.
const OVERLOADED_EVENT: &str = r#"{"type":"error","sequence_number":3,"error":{"message":"Our servers are currently overloaded. Please try again later.","type":"service_unavailable_error","param":null,"code":"server_is_overloaded","headers":{"retry-after":"327","retry-after-ms":"327000"}}}"#;

/// The body of the HTTP 429 the Codex backend answered on 2026-11-18 to a
/// request on an account at its weekly limit.
const REAL_USAGE_LIMIT_BODY: &str = r#"{"error":{"type":"usage_limit_reached","message":"The usage limit has been reached","plan_type":"promax","resets_at":1795103721,"eligible_promo":null,"limit_window_minutes":10080,"resets_in_seconds":66068}}"#;

#[test]
fn the_real_codex_failures_read_as_their_codes() {
    let too_large = ProviderResponseError::from_body(SAVED_PROMPT_TOO_LARGE);
    assert_eq!(
        ErrorCode::of(&too_large),
        Some(ErrorCode::ContextLengthExceeded)
    );
    assert!(!too_large.is_retryable());

    let overloaded = ProviderResponseError::from_body(OVERLOADED_EVENT);
    assert_eq!(
        ErrorCode::of(&overloaded),
        Some(ErrorCode::ServerIsOverloaded)
    );
    assert!(overloaded.is_retryable());

    // The usage limit names itself in `error.type`, not `code`.
    let spent = ProviderResponseError::new(StatusCode::TOO_MANY_REQUESTS, REAL_USAGE_LIMIT_BODY);
    assert_eq!(ErrorCode::of(&spent), Some(ErrorCode::UsageLimitReached));
    assert!(spent.is_retryable());
    assert_eq!(
        ErrorCode::of_report(&crate::error::ErrorReport::from(
            &crate::error::ProviderError::ProviderResponse(spent.clone())
        )),
        Some(ErrorCode::UsageLimitReached)
    );
}

/// A usage limit delivered inside a stream, with no status, is retryable:
/// the plan is served again once the limit resets.
#[test]
fn a_usage_limit_in_a_stream_is_retryable() {
    let event = r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"usage_limit_reached","resets_in_seconds":60}}}"#;
    let reply = ProviderResponseError::from_body(event);
    assert_eq!(ErrorCode::of(&reply), Some(ErrorCode::UsageLimitReached));
    assert!(reply.is_retryable());
}

#[test]
fn every_code_spells_itself_back_and_others_are_kept() {
    let codes = [
        ErrorCode::UsageLimitReached,
        ErrorCode::ServerIsOverloaded,
        ErrorCode::RateLimitExceeded,
        ErrorCode::SlowDown,
        ErrorCode::ServerError,
        ErrorCode::PolicyCapacityUnavailable,
        ErrorCode::ContextLengthExceeded,
        ErrorCode::InvalidPrompt,
        ErrorCode::InvalidEncryptedContent,
        ErrorCode::CyberPolicy,
        ErrorCode::BioPolicy,
        ErrorCode::MisalignmentPolicyViolation,
        ErrorCode::ContentPolicyViolation,
        ErrorCode::UsageNotIncluded,
        ErrorCode::InsufficientQuota,
        ErrorCode::CreditBalanceExhausted,
        ErrorCode::OrganizationUsageLimitExceeded,
        ErrorCode::QuotaExceeded,
        ErrorCode::BillingHardLimitReached,
    ];
    for code in codes {
        assert_eq!(ErrorCode::from_wire(code.as_str()), code, "{code}");
        assert!(!matches!(code, ErrorCode::Other(_)));
    }
    assert_eq!(
        ErrorCode::from_wire("brand_new_code"),
        ErrorCode::Other("brand_new_code".to_owned())
    );
    assert_eq!(ErrorCode::Other("x".to_owned()).as_str(), "x");
    let refusals: Vec<_> = [
        "cyber_policy",
        "bio_policy",
        "misalignment_policy_violation",
        "content_policy_violation",
        "invalid_prompt",
    ]
    .map(|code| ErrorCode::from_wire(code).is_content_refusal())
    .into();
    assert_eq!(refusals, [true, true, true, true, false]);
    assert_eq!(
        ErrorCode::of(&ProviderResponseError::without_status("plain text")),
        None
    );
}
