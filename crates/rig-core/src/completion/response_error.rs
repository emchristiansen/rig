//! The provider's report that a turn failed, typed: its machine code, when
//! it gave one, and its message.
//!
//! ```
//! use rig_core::completion::ResponseError;
//!
//! let failed = ResponseError::coded("server_is_overloaded", "Our servers are busy.");
//! assert_eq!(failed.code.as_deref(), Some("server_is_overloaded"));
//! assert_eq!(failed.to_string(), "server_is_overloaded: Our servers are busy.");
//! let plain = ResponseError::from("the provider ended the reply");
//! assert_eq!(plain.code, None);
//! ```

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// A provider's report that a turn failed: the machine code it gave the
/// failure, when it gave one (a Responses `error.code`, such as
/// `server_is_overloaded`), and its message. A report with no code is the
/// message alone, as every report was before codes were kept.
///
/// It serializes as its message when it has no code, and as
/// `{"code": .., "message": ..}` when it has one; both forms read back.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResponseError {
    /// The provider's machine code for the failure, when it gave one.
    pub code: Option<String>,
    /// What the provider, or Rig on its behalf, says went wrong.
    pub message: String,
}

impl ResponseError {
    /// A report with no machine code.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            code: None,
            message: message.into(),
        }
    }

    /// A report the provider gave the machine code `code`.
    pub fn coded(code: impl Into<String>, message: impl Into<String>) -> Self {
        let code = Some(code.into()).filter(|code| !code.is_empty());
        Self {
            code,
            message: message.into(),
        }
    }
}

impl From<String> for ResponseError {
    fn from(message: String) -> Self {
        Self::new(message)
    }
}

impl From<&str> for ResponseError {
    fn from(message: &str) -> Self {
        Self::new(message)
    }
}

/// `code: message`, or the message alone when there is no code.
impl std::fmt::Display for ResponseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.code {
            Some(code) => write!(f, "{code}: {}", self.message),
            None => f.write_str(&self.message),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Repr {
    Message(String),
    Coded {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<String>,
        message: String,
    },
}

impl Serialize for ResponseError {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match &self.code {
            None => Repr::Message(self.message.clone()),
            Some(code) => Repr::Coded {
                code: Some(code.clone()),
                message: self.message.clone(),
            },
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ResponseError {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match Repr::deserialize(deserializer)? {
            Repr::Message(message) => Self::new(message),
            Repr::Coded { code, message } => Self {
                code: code.filter(|code| !code.is_empty()),
                message,
            },
        })
    }
}

#[cfg(test)]
mod tests;
