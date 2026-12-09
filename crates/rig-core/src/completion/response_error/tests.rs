use super::*;
use serde_json::json;

#[test]
fn a_report_reads_back_in_both_forms() {
    let plain = ResponseError::new("boom");
    assert_eq!(
        serde_json::to_value(&plain).expect("serializes"),
        json!("boom")
    );
    let coded = ResponseError::coded("server_error", "boom");
    let value = serde_json::to_value(&coded).expect("serializes");
    assert_eq!(value, json!({"code": "server_error", "message": "boom"}));
    for report in [plain, coded] {
        let value = serde_json::to_value(&report).expect("serializes");
        assert_eq!(
            serde_json::from_value::<ResponseError>(value).expect("reads"),
            report
        );
    }
    let without_code: ResponseError =
        serde_json::from_value(json!({"message": "m"})).expect("reads");
    assert_eq!(without_code, ResponseError::new("m"));
}

#[test]
fn it_reads_as_code_and_message() {
    assert_eq!(ResponseError::coded("c", "m").to_string(), "c: m");
    assert_eq!(ResponseError::coded("", "m"), ResponseError::new("m"));
    assert_eq!(ResponseError::from("m").to_string(), "m");
}
