//! The Codex backend's real usage-limit refusal reads as its typed reset.

use super::*;
use std::time::{Duration, UNIX_EPOCH};

/// The refusal the Codex backend answered on 2026-11-18 to one request on
/// an account at its weekly limit: status, the usage headers and the body
/// as received (the request, cookie and Cloudflare headers left out).
const REAL_USAGE_LIMIT_STATUS: u16 = 429;
const REAL_USAGE_LIMIT_HEADERS: &[(&str, &str)] = &[
    ("content-type", "application/json"),
    ("x-codex-active-limit", "premium"),
    ("x-codex-plan-type", "promax"),
    ("x-codex-primary-used-percent", "100"),
    ("x-codex-secondary-used-percent", "0"),
    ("x-codex-primary-window-minutes", "10080"),
    ("x-codex-primary-over-secondary-limit-percent", "0"),
    ("x-codex-secondary-window-minutes", "0"),
    ("x-codex-primary-reset-after-seconds", "66069"),
    ("x-codex-secondary-reset-after-seconds", "0"),
    ("x-codex-primary-reset-at", "1795103722"),
    ("x-codex-secondary-reset-at", ""),
    ("x-codex-credits-has-credits", "False"),
    ("x-codex-credits-balance", "0"),
    ("x-codex-credits-unlimited", "False"),
];
const REAL_USAGE_LIMIT_BODY: &str = r#"{"error":{"type":"usage_limit_reached","message":"The usage limit has been reached","plan_type":"promax","resets_at":1795103721,"eligible_promo":null,"limit_window_minutes":10080,"resets_in_seconds":66068}}"#;

fn real_refusal(extra: &[(&'static str, &'static str)]) -> ProviderResponseError {
    let mut headers = http::HeaderMap::new();
    for (name, value) in REAL_USAGE_LIMIT_HEADERS.iter().chain(extra) {
        headers.insert(*name, http::HeaderValue::from_static(value));
    }
    ProviderResponseError::new(
        http::StatusCode::from_u16(REAL_USAGE_LIMIT_STATUS).expect("a status"),
        REAL_USAGE_LIMIT_BODY,
    )
    .with_headers(Some(headers))
}

#[test]
fn the_real_refusal_reads_as_its_reset() {
    let limit = UsageLimit::of(&real_refusal(&[])).expect("a usage limit");
    assert_eq!(limit.resets_in, Some(Duration::from_secs(66_068)));
    assert_eq!(
        limit.resets_at,
        Some(UNIX_EPOCH + Duration::from_secs(1_795_103_721))
    );
    assert_eq!(limit.limit_window, Some(Duration::from_secs(10_080 * 60)));
    assert_eq!(limit.plan_type.as_deref(), Some("promax"));
    assert_eq!(limit.reached, None);
    assert_eq!(
        limit.primary,
        Some(UsageWindow {
            used_percent: Some(100.0),
            window: Some(Duration::from_secs(10_080 * 60)),
            reset_after: Some(Duration::from_secs(66_069)),
            reset_at: Some(UNIX_EPOCH + Duration::from_secs(1_795_103_722)),
        })
    );
    // The empty `reset-at` is no reset time.
    assert_eq!(
        limit.secondary,
        Some(UsageWindow {
            used_percent: Some(0.0),
            window: Some(Duration::ZERO),
            reset_after: Some(Duration::ZERO),
            reset_at: None,
        })
    );
    let refused_at = UNIX_EPOCH + Duration::from_secs(1_795_103_721 - 66_068);
    assert_eq!(
        limit.reset_wait(refused_at),
        Some(Duration::from_secs(66_068))
    );
}

#[test]
fn the_limit_reached_header_reads_typed() {
    for (value, reached) in [
        (
            "workspace_owner_credits_depleted",
            LimitReachedType::WorkspaceOwnerCreditsDepleted,
        ),
        (
            "workspace_member_credits_depleted",
            LimitReachedType::WorkspaceMemberCreditsDepleted,
        ),
        (
            "workspace_owner_usage_limit_reached",
            LimitReachedType::WorkspaceOwnerUsageLimitReached,
        ),
        (
            "workspace_member_usage_limit_reached",
            LimitReachedType::WorkspaceMemberUsageLimitReached,
        ),
        (
            "a_new_kind",
            LimitReachedType::Other("a_new_kind".to_owned()),
        ),
    ] {
        assert_eq!(LimitReachedType::from_wire(value), reached);
        assert_eq!(reached.as_str(), value);
    }
    let limit = UsageLimit::of(&real_refusal(&[(
        "x-codex-rate-limit-reached-type",
        "workspace_member_usage_limit_reached",
    )]))
    .expect("a usage limit");
    assert_eq!(
        limit.reached,
        Some(LimitReachedType::WorkspaceMemberUsageLimitReached)
    );
}

/// A refusal inside a stream names its reset under `response.error`; with
/// only `resets_in_seconds` the wait is that many seconds. A refusal that
/// names no reset has none, and another failure is no usage limit.
#[test]
fn other_shapes_and_other_failures() {
    let streamed = ProviderResponseError::from_body(
        r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"usage_limit_reached","resets_in_seconds":60}}}"#,
    );
    let limit = UsageLimit::of(&streamed).expect("a usage limit");
    assert_eq!(
        limit.reset_wait(SystemTime::now()),
        Some(Duration::from_secs(60))
    );
    assert_eq!(limit.primary, None);
    let bare = ProviderResponseError::from_body(r#"{"error":{"code":"usage_limit_reached"}}"#);
    assert_eq!(
        UsageLimit::of(&bare).map(|limit| limit.reset_wait(SystemTime::now())),
        Some(None)
    );
    let busy = ProviderResponseError::from_body(r#"{"error":{"code":"server_is_overloaded"}}"#);
    assert_eq!(UsageLimit::of(&busy), None);
}

#[test]
fn unrepresentable_absolute_times_fall_back_to_relative_times() {
    let mut headers = http::HeaderMap::new();
    headers.insert("x-codex-primary-reset-at", u64::MAX.into());
    headers.insert("x-codex-primary-reset-after-seconds", 7.into());
    for (relative, wait) in [("", 7), (r#","resets_in_seconds":12"#, 12)] {
        let body = format!(
            r#"{{"error":{{"code":"usage_limit_reached","resets_at":{}{relative}}}}}"#,
            u64::MAX
        );
        let reply = ProviderResponseError::from_body(body).with_headers(Some(headers.clone()));
        let limit = UsageLimit::of(&reply).expect("usage limit");
        assert_eq!(limit.resets_at, None);
        assert_eq!(
            limit.primary.as_ref().expect("primary window").reset_at,
            None
        );
        assert_eq!(
            limit.reset_wait(UNIX_EPOCH),
            Some(Duration::from_secs(wait))
        );
    }
}

#[test]
fn reset_fields_follow_the_error_that_supplied_the_code() {
    for body in [
        r#"{"type":"error","code":"usage_limit_reached","resets_in_seconds":60}"#,
        r#"{"error":{"type":"usage_limit_reached","resets_in_seconds":60}}"#,
        r#"{"error":{"resets_in_seconds":5},"response":{"error":{"code":"usage_limit_reached","resets_in_seconds":60}}}"#,
    ] {
        let reply = ProviderResponseError::from_body(body);
        assert_eq!(
            UsageLimit::of(&reply).expect("usage limit").resets_in,
            Some(Duration::from_secs(60))
        );
    }
}
