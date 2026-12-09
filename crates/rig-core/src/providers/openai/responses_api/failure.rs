//! A Responses or Codex failure as the provider reported it, typed: what an
//! `error` event or a `response.failed` terminal event says, kept apart from
//! a failure of Rig's own.
//!
//! ```
//! use rig_core::error::ProviderError;
//! use rig_core::providers::openai::responses_api::error_code::ErrorCode;
//! use rig_core::providers::openai::responses_api::failure::ResponsesFailure;
//!
//! let failed = ProviderError::from_provider_body(
//!     r#"{"type":"response.failed","response":{"status":"failed","error":{"code":"server_error","message":"boom"}}}"#,
//! );
//! let failure = ResponsesFailure::of(&failed).expect("the provider reported it");
//! assert_eq!(failure.code, Some(ErrorCode::ServerError));
//! assert_eq!(failure.message.as_deref(), Some("boom"));
//! assert!(ResponsesFailure::of(&ProviderError::Response("ours".into())).is_none());
//! ```

use serde_json::Value;

use crate::error::ProviderError;
use crate::provider_response::ProviderResponseError;
use crate::providers::chatgpt::usage_limit::UsageLimit;
use crate::providers::openai::responses_api::error_code::ErrorCode;

/// The error the provider reported: an `error` event's `error` (or the
/// event itself, in its flat form), a `response.failed` event's
/// `response.error`, or an HTTP error body's `error`. Each field the
/// provider left out, or gave empty, is `None`.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ResponsesFailure {
    /// The machine code, typed ([`ErrorCode::of`]): the error's `code`,
    /// else its `type`, where the Codex usage limit names itself.
    pub code: Option<ErrorCode>,
    /// The error's `type`, such as `invalid_request_error` or
    /// `service_unavailable_error`.
    pub error_type: Option<String>,
    /// The error's `message`.
    pub message: Option<String>,
    /// The error's `param`, the request field it is about.
    pub param: Option<String>,
    /// The usage limit, when the failure is a spent ChatGPT plan: its reset
    /// from the body's `resets_in_seconds`, `resets_at` and
    /// `limit_window_minutes`, and from the `x-codex-*` headers when the
    /// reply carried headers (an HTTP refusal; an event inside a stream has
    /// none of its own).
    pub usage_limit: Option<UsageLimit>,
}

impl ResponsesFailure {
    /// The failure the provider reported, when `error` preserves its reply;
    /// `None` for a failure of Rig's own (a malformed reply, a transport
    /// fault) or a reply that holds no error.
    pub fn of(error: &ProviderError) -> Option<Self> {
        Self::of_reply(error.provider_response()?)
    }

    /// The failure `reply`'s body reports; `None` when it holds no error.
    pub fn of_reply(reply: &ProviderResponseError) -> Option<Self> {
        let doc: Value = serde_json::from_str(&reply.body).ok()?;
        let nested = ["/response/error", "/error"]
            .iter()
            .find_map(|pointer| doc.pointer(pointer).filter(|error| error.is_object()));
        // The flat `error` event is the error itself; its `type` is the
        // event's tag, not the error's.
        let flat = doc.get("type").and_then(Value::as_str) == Some("error");
        let (error, error_type) = match nested {
            Some(error) => (error, text(error, "type")),
            None if flat => (&doc, None),
            None => return None,
        };
        Some(Self {
            code: ErrorCode::of(reply),
            error_type,
            message: text(error, "message"),
            param: text(error, "param"),
            usage_limit: UsageLimit::of(reply),
        })
    }
}

/// `value`'s nonempty string `field`.
fn text(value: &Value, field: &str) -> Option<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
}

#[cfg(test)]
mod tests;
