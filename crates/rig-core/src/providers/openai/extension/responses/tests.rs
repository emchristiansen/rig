//! The Responses section serializes every field under `"openai.responses"`,
//! and none of them writes a body leaf the request or its generation
//! options own.

use super::*;
use crate::completion::ProviderOptions;
use crate::providers::openai::extension::{OpenAiExt, OpenAiOptions};
use serde_json::json;

fn fully_set() -> OpenAiResponsesOptions {
    OpenAiResponsesOptions::default()
        .input([json!({"type": "compaction", "id": "cmp_1"})])
        .reasoning_summary(ReasoningSummary::Detailed)
        .reasoning_mode(ReasoningMode::Pro)
        .reasoning_context(ReasoningContext::AllTurns)
        .include([
            Include::FileSearchCallResults,
            Include::MessageOutputTextLogprobs,
        ])
        .conversation("conv_1")
        .truncation(Truncation::Disabled)
        .context_management([ContextManagement::compaction(None)])
        .prompt_cache_comparison("resp_0")
        .background(true)
        .max_tool_calls(4)
        .top_logprobs(5)
        .access_programs(AccessPrograms::cyber(CyberAccess::DaybreakBlue))
}

fn sections() -> Value {
    let entry = ProviderOptions::new()
        .with::<OpenAiExt>(&OpenAiOptions::default().responses(fully_set()))
        .expect("the options are sections");
    serde_json::to_value(entry.get::<OpenAiExt>()).expect("the sections serialize")
}

#[test]
fn a_fully_set_section_serializes_under_its_route() {
    assert_eq!(
        sections(),
        json!({"openai.responses": {
            "input": [{"type": "compaction", "id": "cmp_1"}],
            "reasoning": {"summary": "detailed", "mode": "pro", "context": "all_turns"},
            "include": ["file_search_call.results", "message.output_text.logprobs"],
            "conversation": "conv_1",
            "truncation": "disabled",
            "context_management": [{"type": "compaction"}],
            "prompt_cache_options": {"comparison_response_id": "resp_0"},
            "background": true,
            "max_tool_calls": 4,
            "top_logprobs": 5,
            "access_programs": {"cyber": "daybreak_blue"}
        }})
    );
}

/// The JSON pointer of every leaf under `value`.
fn leaves(value: &Value, at: String, out: &mut Vec<String>) {
    match value {
        Value::Object(fields) if !fields.is_empty() => {
            for (key, value) in fields {
                leaves(value, format!("{at}/{key}"), out);
            }
        }
        _ => out.push(at),
    }
}

/// The body leaves the Responses wire writes itself or maps a
/// `GenerationOptions` field to (section 2.3 of `TYPED_OPTIONS.md`).
const RESERVED: &[&str] = &[
    "/model",
    "/input",
    "/instructions",
    "/max_output_tokens",
    "/temperature",
    "/tool_choice",
    "/tools",
    "/stream",
    "/text/format",
    "/text/verbosity",
    "/reasoning/effort",
    "/prompt_cache_options/ttl",
    "/prompt_cache_options/mode",
    "/prompt_cache_retention",
    "/service_tier",
    "/parallel_tool_calls",
    "/top_p",
];

/// The leaves the wire claims and places beside its own encoding.
const CLAIMED: &[&str] = &["/input"];

/// No leaf of a fully set section is, contains or sits inside a reserved
/// leaf, unless the wire claims it.
#[test]
fn no_field_writes_a_reserved_leaf() {
    let mut written = Vec::new();
    leaves(&sections()["openai.responses"], String::new(), &mut written);
    written.retain(|leaf| !CLAIMED.contains(&leaf.as_str()));
    for leaf in &written {
        for reserved in RESERVED {
            assert!(
                leaf != reserved
                    && !leaf.starts_with(&format!("{reserved}/"))
                    && !reserved.starts_with(&format!("{leaf}/")),
                "{leaf} writes the reserved {reserved}"
            );
        }
    }
}

/// Each reason the Responses and Codex backends send reads as its own
/// variant and spells itself back as the wire does; another reason is kept
/// verbatim in `Other`, and an absent or empty one is no reason.
#[test]
fn incomplete_reasons_read_typed_and_spell_back() {
    for (wire, reason) in [
        ("max_output_tokens", IncompleteReason::MaxOutputTokens),
        ("content_filter", IncompleteReason::ContentFilter),
        ("max_messages", IncompleteReason::MaxMessages),
        ("steered", IncompleteReason::Steered),
        ("interrupted", IncompleteReason::Interrupted),
        (
            "max_tool_calls",
            IncompleteReason::Other("max_tool_calls".to_owned()),
        ),
    ] {
        assert_eq!(IncompleteReason::from_wire(wire), reason, "{wire}");
        assert_eq!(reason.as_str(), wire);
        assert_eq!(reason.to_string(), wire);
    }
    assert_eq!(IncompleteReason::of(Some("")), None);
    assert_eq!(IncompleteReason::of(None), None);
}

/// The OpenAI and ChatGPT extras give a reply's incomplete reason typed.
#[test]
fn the_extras_read_the_incomplete_reason_typed() {
    use crate::completion::ReplyExtras;
    use crate::message::Api;
    use crate::providers::chatgpt::extension::ChatGptExtras;
    use crate::providers::openai::extension::OpenAiExtras;
    let api = Api::from_static("openai.responses");
    let raw = json!({"status": "incomplete", "incomplete_details": {"reason": "steered"}});
    let openai = OpenAiExtras::from_reply(&api, &raw).expect("the view reads");
    assert_eq!(openai.incomplete_reason, Some(IncompleteReason::Steered));
    let chatgpt = ChatGptExtras::from_reply(&api, &raw).expect("the view reads");
    assert_eq!(chatgpt.incomplete_reason, Some(IncompleteReason::Steered));
    let complete =
        ChatGptExtras::from_reply(&api, &json!({"status": "completed"})).expect("the view reads");
    assert_eq!(complete.incomplete_reason, None);
}
