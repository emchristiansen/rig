//! The Codex backend's real failures, through the Responses decoder, come
//! back with the provider's code, type and message typed.

use super::*;
use crate::completion::CompletionRequest;
use crate::providers::openai::OpenAIConfig;
use crate::providers::openai::responses_api::wire::Responses;
use crate::wire::{Mode, WireFrame, decode_reply};
use std::time::Duration;

/// A stream `error` event the Codex backend sent for a prompt too large for
/// the context window.
const SAVED_PROMPT_TOO_LARGE: &str = r#"{"type":"error","sequence_number":3,"error":{"message":"Your input exceeds the context window of this model. Please adjust your input and try again.","type":"invalid_request_error","param":"input","code":"context_length_exceeded"}}"#;

/// The stream `error` event the Codex backend sent on 2026-11-18 when
/// overloaded.
const OVERLOADED_EVENT: &str = r#"{"type":"error","sequence_number":3,"error":{"message":"Our servers are currently overloaded. Please try again later.","type":"service_unavailable_error","param":null,"code":"server_is_overloaded","headers":{"retry-after":"327","retry-after-ms":"327000"}}}"#;

/// The error the Responses decoder returns for a stream of `frames`.
fn streamed_failure(frames: &[&str]) -> ProviderError {
    let wire = Responses::new(OpenAIConfig::new("sk-test"), "gpt-5.4");
    let frames = frames
        .iter()
        .map(|frame| WireFrame::Text((*frame).to_owned()));
    decode_reply(
        &wire,
        &CompletionRequest::new("hi"),
        Mode::Streaming,
        frames,
    )
    .expect_err("the reply failed")
}

#[test]
fn a_stream_error_event_keeps_its_code_type_and_message() {
    let failure = ResponsesFailure::of(&streamed_failure(&[SAVED_PROMPT_TOO_LARGE]))
        .expect("the provider reported it");
    assert_eq!(failure.code, Some(ErrorCode::ContextLengthExceeded));
    assert_eq!(failure.error_type.as_deref(), Some("invalid_request_error"));
    assert_eq!(
        failure.message.as_deref(),
        Some(
            "Your input exceeds the context window of this model. Please adjust your input and try again."
        )
    );
    assert_eq!(failure.param.as_deref(), Some("input"));
    assert_eq!(failure.usage_limit, None);

    let overloaded = streamed_failure(&[OVERLOADED_EVENT]);
    let failure = ResponsesFailure::of(&overloaded).expect("the provider reported it");
    assert_eq!(failure.code, Some(ErrorCode::ServerIsOverloaded));
    assert_eq!(
        failure.error_type.as_deref(),
        Some("service_unavailable_error")
    );
    assert_eq!(failure.param, None);
    assert!(overloaded.is_retryable());
}

/// A failed end with `server_error` is the provider's report, told apart
/// from a failure of Rig's own.
#[test]
fn a_failed_terminal_event_is_the_providers_report() {
    let failed = r#"{"type":"response.failed","sequence_number":2,"response":{"id":"resp_1","object":"response","status":"failed","error":{"code":"server_error","message":"An error occurred while processing your request."}}}"#;
    let failure =
        ResponsesFailure::of(&streamed_failure(&[failed])).expect("the provider reported it");
    assert_eq!(failure.code, Some(ErrorCode::ServerError));
    assert_eq!(
        failure.message.as_deref(),
        Some("An error occurred while processing your request.")
    );
    assert_eq!(
        ResponsesFailure::of(&ProviderError::Response("ours".to_owned())),
        None
    );
}

/// A spent plan's failure inside a stream carries its reset.
#[test]
fn a_usage_limit_failure_carries_its_reset() {
    let spent = r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"usage_limit_reached","message":"You've hit your usage limit.","resets_in_seconds":3600}}}"#;
    let failure =
        ResponsesFailure::of(&streamed_failure(&[spent])).expect("the provider reported it");
    assert_eq!(failure.code, Some(ErrorCode::UsageLimitReached));
    let limit = failure.usage_limit.expect("a usage limit");
    assert_eq!(limit.resets_in, Some(Duration::from_secs(3600)));
}

/// The flat form of an `error` event, with no nested `error`: its `type` is
/// the event's tag, so the failure has no error type.
#[test]
fn a_flat_error_event_reads_too() {
    let reply = ProviderResponseError::from_body(
        r#"{"type":"error","code":"rate_limit_exceeded","message":"slow down","param":null}"#,
    );
    let failure = ResponsesFailure::of_reply(&reply).expect("an error");
    assert_eq!(failure.code, Some(ErrorCode::RateLimitExceeded));
    assert_eq!(failure.error_type, None);
    assert_eq!(failure.message.as_deref(), Some("slow down"));
    assert_eq!(
        ResponsesFailure::of_reply(&ProviderResponseError::from_body("{}")),
        None
    );
}
