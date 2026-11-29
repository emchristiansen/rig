# Fork add-ons

This directory holds everything Eric's fork (`emchristiansen/rig`) adds to
upstream Rig (`0xPlaygrounds/rig`). The fork is an upstream release tag plus
the crates here and the changes to upstream files listed below. The crates
build on the public API of upstream's crates and edit none of their source.
After merging the next upstream release, only these crates and the listed
changes need adjusting to upstream's changes.

Current upstream base: `v0.47.1`.

## Crates

| Crate | What it provides |
|---|---|
| `rig-live` | The typed adapter for the public Live API (`rig_live::openai`), GPT-Live realtime calls for the ChatGPT subscription (`rig_live::chatgpt`), and their shared support code (`rig_live::support`). |
| `rig-webrtc` | The WebRTC transport those realtime calls use. |
| `rig-codex` | The ChatGPT subscription's Codex contract over Rig's Responses wire: `CodexResponses`, the wire a Codex model encodes with (declared tools and `include` as the caller wrote them, the conversation identity, refused controls), `CodexHttpClient` (exact headers, zstd request compression), the Codex Responses WebSocket session, the typed Responses data, the evidence kept of a frame that failed to decode, and, behind the `completion-observations` feature, a caller-owned ledger of the original server-sent events of one streamed call (`rig_codex::responses_api::observation`). |

The crates are not published; consumers depend on them by Git revision.

They live here rather than under `crates/` because upstream's guard tests
scan `crates/` (for example `tests/core/no_random_ids.rs`) and would need
their allowlists edited for fork code. Being outside that scan exempts
nothing: `rig-live/tests/no_random_ids.rs` holds every crate here to the same
record-replay rule, with its own list of allowed sites and their reasons.

## Every upstream file the fork changes

Keep this list exact. When merging an upstream release, these are the only
places where the fork's side must be re-applied.

| File | Change | Why |
|---|---|---|
| `Cargo.toml` | One entry, `"addons/*"`, with its comment, in `[workspace] members` after `"crates/*"`. | Makes the add-on crates workspace members. |
| `Cargo.lock` | Upstream's lockfile with what Cargo adds for the add-on crates: their packages, the edges those packages' features switch on in packages upstream already locks, and a newer version of a package upstream locks only where an add-on's requirement excludes upstream's. | Follows from the line above. Every other package stays at the version upstream locked. Take upstream's file and let Cargo complete it; never merge it by hand, and never delete and regenerate it, which resolves upstream's own packages again. |
| `flake.nix` | `rustToolchain` reads `./addons/rust-toolchain.toml`; a `shellHook` links `target/` to a per-workspace cache under `~/.cache/cargo-target`. | The workstation's development shell. |
| `flake.lock` | The `rust-overlay` input is newer. | Provides Rust 1.100.0. |
| `.gitignore` | First line `target/` becomes `target`; the `.envrc` line is removed. | The development shell makes `target` a symlink, which `target/` does not match; `.envrc` is tracked. |
| `.cargo/config.toml` | Appended `[registry] global-min-publish-age = "14 days"` and `[resolver] incompatible-publish-age = "deny"`. | The workstation's fourteen-day rule for registry crates. |
| `.github/scripts/check-frozen-release-docs.sh` | The release documents' history is named apart from the PR's base (`UPSTREAM_REF`; in a fork's CI, upstream's `main`, fetched), and a release document that differs from the base passes when it is byte for byte what the newest upstream commit contained in the PR has. | Upstream's guard fails any PR that touches a release document, and a PR that merges an upstream release touches all of them. With the change such a PR passes and every other edit, addition or deletion of a release document still fails. The changed files are listed with rename detection off and their names read NUL-separated and matched literally: with upstream's listing, a document deleted beside an identical one the release added was reported only as the added one, and a document moved out of the set, or one whose name Git quotes, was not seen at all. In upstream's own repository the rule is unchanged and that listing is the one difference. Tested by `addons/test_release_docs_guard.py`, which the fork's workflow runs. |
| `crates/rig-core/src/completion/history.rs` | `ReplayTarget` gains `replays_when_last`, default `false`; `paired` reads it for the last block of a turn as written, so an item that needs the item after it is kept there when the target says so. | A divergence from upstream Rig's replay rule, which never sends a Responses reasoning item without the item it preceded, so a turn that holds only reasoning, or ends in it, loses that reasoning. Every target but the one below keeps upstream's rule. A reasoning item whose following block exists but is not replayed as its item is still not sent. |
| `crates/rig-core/src/completion/history.rs`, `crates/rig-core/src/operation/completion.rs`, `crates/rig-core/src/completion/request.rs` | `Completion::prepare_with_sent_ids` returns the prepared request with a `history::SentIds`: for each tool call of the history as the caller gave it, by (message, block), the call id the encoded request spells for it (`Sent::Under`) or that it is not sent as a call (`Sent::Not`); results are found in the body under their call's stated id. `adapt_stated` records the id `Renamed::claim` gave each call as `assistant` shapes it (`Landed`), and a call is stated as sent when the final adapted history holds a call under that id, spelled by `WireIds`; nothing is written into any block, and `reshaped` runs as upstream runs it. `Memo` keeps the ids of its prefix; `insert_after_leading_system` returns where the documents went (`Inserted`). `Operation::prepare` is the same path without the statement. Nothing sent changes. Tested by `crates/rig-core/src/completion/history/tests/sent_ids.rs`, a file the fork adds, declared in `history/tests.rs`. | A consumer that checks its own requests needs the ids stated, not inferred: the renamer is private, and reconstructing its result from the body admitted wrong bodies. |
| `crates/rig-core/src/providers/openai/responses_api/wire.rs` | `Responses` answers `replays_when_last` with `true` for a reasoning item on the Codex contract (`ResponsesContract::Codex`, the ChatGPT backend) only. | The fork's consumer, Muninn's Conta, serves turns that hold only reasoning and must replay them (its spec: "Reasoning continuity is preserved"); the fork's earlier line sent such items. That the ChatGPT backend accepts them, and that its own client keeps them in the history it sends, is not tested here. Tested by `addons/rig-codex/src/responses_api/trailing_reasoning_tests.rs`. |
| `crates/rig-core/src/providers/openai/extension/responses.rs`, `crates/rig-core/src/providers/chatgpt/extension.rs` | `PromptCacheOptions` gains `ttl: Option<String>` (the wire's spelling, such as `"12h"`) beside `comparison_response_id`, with a builder for each; `prompt_cache_comparison` keeps a `ttl` already set. `ChatGptResponses` gains `prompt_cache_options: Option<PromptCacheOptions>`, set by `ChatGptOptions::prompt_cache_options`. Tested by `chatgpt_prompt_cache_options_reach_the_request_typed_and_through_additional_params` in `crates/rig-core/src/providers/openai/responses_api/wire/tests/provider_options.rs`, a test the fork adds, and the fully set section in `chatgpt/extension/tests.rs`. | Upstream gives the ChatGPT provider no typed way to send `prompt_cache_options`: an `openai` entry is not read there, and the backend's option table (`codex()` in `providers/openai/options.rs`) drops `GenerationOptions::cache`'s `CacheRetention::Long`, so a longer cache could be asked for only through raw `additional_params`. On OpenAI's own Responses route the cache retention still sends `ttl`; the field's documentation says to leave it unset there. |
| `crates/rig-core/src/providers/openai/extension/responses.rs`, `.../extension/mod.rs`, `crates/rig-core/src/providers/chatgpt/extension.rs`, `crates/rig-core/src/providers/openai/responses_api/streaming.rs` | `IncompleteReason` (`MaxOutputTokens`, `ContentFilter`, `MaxMessages`, `Steered`, `Interrupted`, `Other(String)`); the OpenAI and ChatGPT extras' `incomplete_reason` is typed; `finish_reason_of` gives an unmapped reason as `FinishReason::Other(reason)`, without the "incomplete: " prefix. | Callers read the reason without string matching. |
| `crates/rig-core/src/providers/openai/responses_api/error_code.rs` (new), `.../responses_api/mod.rs`, `crates/rig-core/src/provider_response.rs` | `ErrorCode`, the Responses and Codex machine codes (from `machine_code()`) with `Other(String)`; `usage_limit_reached` joins the transient codes. | A caller tells a spent plan, an overload and a refusal apart by type, and a usage limit inside a stream is retryable. |
| `crates/rig-core/src/error/retry.rs` | `ErrorReport::retry_after` reads `retry-after-ms` and `retry-after` from the `headers` object a body's `error` (or `response.error`) carries, after the real headers. | The Codex backend's stream `error` event nests its wait there. |
| `crates/rig-core/src/providers/chatgpt/usage_limit.rs` (new), `.../chatgpt/mod.rs` | `UsageLimit`, `UsageWindow` and `LimitReachedType`: a Codex usage-limit refusal's reset (`resets_at`, `resets_in_seconds`, `limit_window_minutes`), its `x-codex-primary-*`/`x-codex-secondary-*` windows and its `x-codex-rate-limit-reached-type`. | The wait until a spent plan is served again, typed. |
| `crates/rig-core/src/completion/response_error.rs` (new), `completion/request.rs`, `operation/completion.rs`, and the providers that report a failed turn | `CompletionResponse::error` and `Finish::error` are `Option<ResponseError>` (`code`, `message`); a report with no code is its message alone, and serializes as before. | The code a provider gave a failed turn reaches the caller apart from its text. |
| `crates/rig-core/src/providers/openai/responses_api/failure.rs` (new), `.../responses_api/mod.rs` | `ResponsesFailure`: the `code` (`ErrorCode`), `error_type`, `message`, `param` and `usage_limit` of the failure a Responses `error` or `response.failed` event, or an error body, reports, read from the error Rig returns; `None` for a failure of Rig's own. | A failed end with `server_error` is told apart from Rig's own fault, by type. |

Files the fork adds outside this directory: `.envrc` (`use flake`), `crates/rig-core/src/completion/history/tests/sent_ids.rs` (the tests of the stated call ids above), and `.github/workflows/addons.yaml`, which runs the add-on crates' format check, lints and tests, and `addons/test_release_docs_guard.py`, on pull requests. A directory directly under `addons/` must be a crate: the workspace takes every one as a member. Upstream's own gate (`.github/workflows/ci.yaml`) runs on the fork unchanged: on a pull request it runs the checks `cargo xtask verify --plan` selects for the change, and on a manual dispatch (`gh workflow run ci.yaml --ref <branch>`) every check in full, whose test job runs the whole workspace, the add-ons included, under all features. Before v0.47 that full run lived in `slow.yaml` and ran only in upstream's repository, and the fork changed its condition so that a dispatch could run it; v0.47 removed `slow.yaml`, and with it that change.

Upstream's `rust-toolchain.toml` is deliberately unchanged. Upstream's CI
reads it, so upstream's own format and lint checks run on the toolchain
upstream wrote them for. The development shell takes its toolchain from
`addons/rust-toolchain.toml` instead.

## Merging an upstream release

1. Merge the release tag into the fork's line. Expect conflicts only in the
   files listed above; take upstream's side and re-apply the listed change.
2. Take upstream's `Cargo.lock` as the release has it and let Cargo complete
   it for the add-on crates (`cargo metadata`); a `--locked` build then
   passes. Do not delete the file and regenerate it: that resolves upstream's
   own packages again, to versions upstream did not lock. Compare the result
   with upstream's by package and version, not by reading the text: the
   difference must be only what the add-ons need.
3. Build and test the add-on crates and fix what upstream's API changes broke.
4. Update "Current upstream base" above.
