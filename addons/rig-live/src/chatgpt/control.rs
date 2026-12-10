//! The long-lived control socket of a GPT-Live call. One connection carries
//! many session events and commands, so this is a session rather than a
//! single request/response wire.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use futures::{SinkExt, StreamExt, future::poll_fn};

use super::call::{CallId, LiveCalls};
use super::{ClientEvent, ContextChannel, ServerEvent};
use crate::support::error::CorruptFrame;
use rig_core::error::ProviderError;
use rig_core::ws_client::{ConnectOptions, Frame, FrameSink, WebSocket, WebSocketClientExt};

/// How long the handshake may take unless the caller says otherwise.
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// The control socket of one call: typed server events in, typed client
/// events out.
///
/// Reads and writes on this session are sequential. A
/// read future dropped before it resolves loses no frame only when the
/// backend's receive is cancel-safe, as `rig-tungstenite`'s is.
pub struct ControlSocket {
    connection: Mutex<WebSocket>,
    call_id: CallId,
    close: CloseProgress,
}

/// Progress of one close frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CloseStep {
    #[default]
    Pending,
    Flushing,
    Done,
}

#[derive(Clone, Copy, Debug, Default)]
struct CloseProgress {
    session: CloseStep,
    transport: CloseStep,
}

impl CloseStep {
    async fn send(&mut self, sink: &mut FrameSink, frame: Frame) -> Result<(), ProviderError> {
        if *self == Self::Pending {
            poll_fn(|cx| sink.as_mut().poll_ready(cx))
                .await
                .map_err(ProviderError::from_transport_error)?;
            sink.as_mut()
                .start_send(frame)
                .map_err(ProviderError::from_transport_error)?;
            *self = Self::Flushing;
        }
        if *self == Self::Flushing {
            sink.flush()
                .await
                .map_err(ProviderError::from_transport_error)?;
            *self = Self::Done;
        }
        Ok(())
    }
}

impl LiveCalls {
    /// Join the control socket of `call_id` over `backend`, with a 30 second
    /// handshake timeout. The credential source, when one is set, is read
    /// once here. A rejected upgrade keeps its status, headers, body
    /// and request id.
    pub async fn connect_control<W: WebSocketClientExt>(
        &self,
        backend: &W,
        call_id: CallId,
    ) -> Result<ControlSocket, ProviderError> {
        self.connect_control_with_timeout(backend, call_id, Some(DEFAULT_CONNECT_TIMEOUT))
            .await
    }

    /// [`Self::connect_control`] with `timeout` for the handshake; `None`
    /// sets no deadline.
    pub async fn connect_control_with_timeout<W: WebSocketClientExt>(
        &self,
        backend: &W,
        call_id: CallId,
        timeout: Option<Duration>,
    ) -> Result<ControlSocket, ProviderError> {
        let mut request = self.control_request(&call_id)?;
        if let Some(stamp) = self.credential_stamp() {
            stamp.authorize(request.headers_mut()).await?;
        }
        let connection = backend
            .connect(request, ConnectOptions::new().with_timeout(timeout))
            .await
            .map_err(|error| {
                let request_id = error.non_success_headers().and_then(|headers| {
                    crate::headers::request_id_from(headers, self.request_id_header())
                });
                ProviderError::from_transport_error(error).with_provider_request_id(request_id)
            })?;
        Ok(ControlSocket::from_connection(connection, call_id))
    }
}

impl ControlSocket {
    /// A control socket over a connection the caller opened for `call_id`,
    /// for example with [`LiveCalls::control_request`].
    pub fn from_connection(connection: WebSocket, call_id: CallId) -> Self {
        Self {
            connection: Mutex::new(connection),
            call_id,
            close: CloseProgress::default(),
        }
    }

    fn connection(&mut self) -> &mut WebSocket {
        self.connection
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// The call this socket controls.
    #[must_use]
    pub fn call_id(&self) -> &CallId {
        &self.call_id
    }

    /// The next server event. `Ok(None)` means the server ended the socket,
    /// with or without a close frame. Pings and pongs are skipped. A frame
    /// that does not decode, including a binary frame that is not UTF-8, is
    /// [`ControlError::CorruptFrame`] carrying the frame as received.
    pub async fn next_event(&mut self) -> Result<Option<ServerEvent>, ControlError> {
        loop {
            let frame = self
                .connection()
                .stream
                .next()
                .await
                .transpose()
                .map_err(ProviderError::from_transport_error)?;
            let text = match frame {
                None | Some(Frame::Close(_)) => return Ok(None),
                Some(Frame::Ping(_) | Frame::Pong(_)) => continue,
                Some(Frame::Text(text)) => text,
                Some(Frame::Binary(bytes)) => {
                    String::from_utf8(bytes.to_vec()).map_err(|error| {
                        let reason = serde::de::Error::custom(error.utf8_error());
                        CorruptFrame::bytes(error.into_bytes(), reason)
                    })?
                }
            };
            return Ok(Some(ServerEvent::parse(&text)?));
        }
    }

    /// Send one client event as a text frame.
    pub async fn send(&mut self, event: &ClientEvent) -> Result<(), ProviderError> {
        let text = serde_json::to_string(event)?;
        self.connection()
            .sink
            .send(Frame::Text(text))
            .await
            .map_err(ProviderError::from_transport_error)
    }

    /// Answer the delegation `delegation_item_id` with `text`, sent as
    /// consecutive `delegation.context.append` events of at most
    /// [`CONTEXT_APPEND_MAX_BYTES`](super::CONTEXT_APPEND_MAX_BYTES) bytes.
    pub async fn append_delegation_context(
        &mut self,
        delegation_item_id: &str,
        channel: Option<ContextChannel>,
        text: &str,
    ) -> Result<(), ProviderError> {
        for event in ClientEvent::delegation_context_append(delegation_item_id, channel, text) {
            self.send(&event).await?;
        }
        Ok(())
    }

    /// Add `text` to the session's context, sent as consecutive
    /// `session.context.append` events of at most
    /// [`CONTEXT_APPEND_MAX_BYTES`](super::CONTEXT_APPEND_MAX_BYTES) bytes.
    pub async fn append_session_context(
        &mut self,
        channel: Option<ContextChannel>,
        text: &str,
    ) -> Result<(), ProviderError> {
        for event in ClientEvent::session_context_append(channel, text) {
            self.send(&event).await?;
        }
        Ok(())
    }

    /// Flush `session.close` and then a WebSocket close frame to the local transport.
    /// Completion does not wait for the peer to acknowledge either frame.
    ///
    /// The transport close is attempted even when sending `session.close`
    /// fails, and the first error is returned. Each step counts as done only
    /// once its frame flushes. A retry resumes an unfinished flush. Once the
    /// transport close has completed, further calls return `Ok(())` without
    /// sending anything, even if `session.close` was never delivered.
    pub async fn close(&mut self) -> Result<(), ProviderError> {
        if self.close.transport == CloseStep::Done {
            return Ok(());
        }
        let sink = &mut self
            .connection
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .sink;
        let text = serde_json::to_string(&ClientEvent::SessionClose)?;
        let sent = self.close.session.send(sink, Frame::Text(text)).await;
        let closed = self.close.transport.send(sink, Frame::Close(None)).await;
        sent.and(closed)
    }
}

impl std::fmt::Debug for ControlSocket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ControlSocket")
            .field("call_id", &self.call_id)
            .field("session_close", &self.close.session)
            .field("transport_close", &self.close.transport)
            .finish_non_exhaustive()
    }
}

/// A control socket read that failed: the transport failed, or a frame did
/// not decode.
///
/// It does not convert into [`ProviderError`], which has no variant that
/// could carry a corrupt frame; match it, or use [`Self::corrupt_frame`].
#[derive(Debug, thiserror::Error)]
pub enum ControlError {
    /// The transport failed.
    #[error(transparent)]
    Provider(#[from] ProviderError),
    /// A frame did not decode; it is kept as received, and is also this
    /// error's [`source`](std::error::Error::source).
    #[error("{0}")]
    CorruptFrame(#[from] CorruptFrame),
}

impl ControlError {
    /// The corrupt frame, when a frame did not decode.
    #[must_use]
    pub fn corrupt_frame(&self) -> Option<&CorruptFrame> {
        match self {
            Self::CorruptFrame(corrupt) => Some(corrupt),
            Self::Provider(_) => None,
        }
    }
}

/// Native control sockets satisfy Send and Sync.
#[cfg(not(target_family = "wasm"))]
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ControlSocket>();
    assert_send_sync::<LiveCalls>();
};

#[cfg(test)]
mod tests;
