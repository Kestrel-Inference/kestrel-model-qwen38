// SPDX-License-Identifier: Apache-2.0

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INVALID_ARG, KESTREL_OK, KestrelModelBuffer,
    KestrelModelBytes, KestrelModelOutputParser, KestrelModelTokenSpan, empty_model_parser_args,
    empty_model_parser_output, empty_model_parser_push_args,
};
use kestrel_model_protocol::{OutputEvent, OutputParserOptions, ParserMode};
use serde_json::json;

use super::*;

fn content_text(events: &[OutputEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            OutputEvent::Content { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn output_parser_streams_events_flags_and_caches_pending_push_retry() {
    let open = OpenProtocol::new(TempModelDir::qwen38());
    let handle = open.handle();
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let tokens = [PLAN_ID, THINK_CLOSE_ID, DOUBLE_NEWLINE_ID, ANSWER_ID];
    let parser = create_parser(handle, &options);
    let pushed = push_parser(parser, &tokens, true);
    assert_eq!(pushed.status, KESTREL_OK, "error: {}", pushed.error);
    assert_eq!(pushed.flags & 1, 0);
    assert_eq!(
        pushed.events,
        vec![
            OutputEvent::Reasoning {
                text: "plan".to_string()
            },
            OutputEvent::Content {
                text: "answer".to_string()
            },
        ]
    );
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);

    let parser = create_parser(handle, &options);
    let first = push_once(parser, &tokens, true, 0);
    assert_eq!(first.status, KESTREL_ERR_BUFFER_TOO_SMALL);
    assert!(first.events_length > 2);
    let retry = push_once(
        parser,
        &tokens,
        true,
        usize::try_from(first.events_length).expect("required events length"),
    );
    assert_eq!(retry.status, KESTREL_OK, "error: {}", retry.error);
    assert_eq!(retry.events, pushed.events);
    let final_push = push_parser(parser, &[], true);
    assert_eq!(final_push.status, KESTREL_OK);
    assert!(final_push.events.is_empty());
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);

    let stop_options = OutputParserOptions {
        mode: ParserMode::Completion,
        open_thinking: false,
        request: None,
        stop_token_ids: Vec::new(),
        stop_strings: vec!["ld".to_string()],
    };
    let parser = create_parser(handle, &stop_options);
    let pushed = push_parser(parser, &[HELLO_ID, WORLD_ID], false);
    assert_eq!(pushed.status, KESTREL_OK);
    assert_eq!(pushed.flags & 1, 1);
    assert_eq!(pushed.flags & 2, 0);
    assert_eq!(content_text(&pushed.events), "hellowor");
    let after_stop = push_parser(parser, &[WORLD_ID], true);
    assert_eq!(after_stop.status, KESTREL_OK);
    assert!(after_stop.events.is_empty());
    assert_eq!(after_stop.flags & 1, 1);
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);
}

#[test]
fn output_parser_create_and_push_validate_args_with_error_text() {
    let open = OpenProtocol::new(TempModelDir::qwen38());
    let handle = open.handle();
    let mut error_buf = vec![0u8; 256];
    let mut error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    let mut parser: *mut KestrelModelOutputParser = std::ptr::dangling_mut();
    assert_eq!(
        unsafe {
            protocol_output_parser_create(handle, std::ptr::null(), &mut parser, &mut error_text)
        },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());

    let mut parser: *mut KestrelModelOutputParser = null_mut();
    let invalid = b"{not json";
    let mut args = empty_model_parser_args();
    args.options_json = KestrelModelBytes {
        data: invalid.as_ptr(),
        length: invalid.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());
    assert!(error_text.length > 0);

    let mut request = serde_json::Map::new();
    request.insert("tools".to_string(), json!("bad"));
    let bad_tools = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(request),
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
    };
    let options_bytes = serde_json::to_vec(&bad_tools).expect("serialize options");
    args.options_json = KestrelModelBytes {
        data: options_bytes.as_ptr(),
        length: options_bytes.len() as u64,
    };
    error_text.length = 0;
    assert_eq!(
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(parser.is_null());
    let message = String::from_utf8_lossy(
        &error_buf[..usize::try_from(error_text.length)
            .unwrap_or(0)
            .min(error_buf.len())],
    );
    assert!(message.contains("tools must be an array"), "{message}");

    let valid = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let parser = create_parser(handle, &valid);
    let tokens = [PLAN_ID];
    let mut push_args = empty_model_parser_push_args();
    push_args.tokens = KestrelModelTokenSpan {
        data: tokens.as_ptr(),
        length: 1,
    };
    let mut out = empty_model_parser_output();
    out.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { output_parser_push(null_mut(), &push_args, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { output_parser_push(parser, std::ptr::null(), &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { output_parser_push(parser, &push_args, null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    push_args.flags = 2;
    out.error_text.length = 0;
    assert_eq!(
        unsafe { output_parser_push(parser, &push_args, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.error_text.length > 0);
    push_args.flags = 0;
    push_args.tokens = KestrelModelTokenSpan {
        data: std::ptr::null(),
        length: 1,
    };
    out.error_text.length = 0;
    assert_eq!(
        unsafe { output_parser_push(parser, &push_args, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(out.error_text.length > 0);
    let mut small_out = empty_model_parser_output();
    small_out.struct_size = 55;
    assert_eq!(
        unsafe { output_parser_push(parser, &push_args, &mut small_out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(unsafe { output_parser_destroy(parser) }, KESTREL_OK);
    assert_eq!(
        unsafe { output_parser_destroy(null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
}
