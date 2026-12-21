// SPDX-License-Identifier: Apache-2.0

use std::ffi::CString;
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_model_abi::{
    KESTREL_ERR_BUFFER_TOO_SMALL, KESTREL_ERR_INTERNAL, KESTREL_ERR_INVALID_ARG, KESTREL_OK,
    KestrelModelBuffer, KestrelModelBytes, KestrelModelChatOutput, KestrelModelOutputParser,
    KestrelModelProtocol, KestrelModelProtocolCreateArgs, KestrelModelTokenBuffer,
    KestrelModelTokenSpan, empty_model_chat_args, empty_model_chat_output,
    empty_model_detokenize_args, empty_model_parser_args, empty_model_parser_output,
    empty_model_parser_push_args, empty_model_protocol_create_args, empty_model_token_buffer,
    empty_model_tokenize_args,
};
use kestrel_model_protocol::{ChatRenderMetadata, ModelInfo, OutputEvent, OutputParserOptions};
use kestrel_model_qwen4::qwen4::Qwen4TextConfig;
use serde_json::{Value, json};

use super::{
    output_parser_destroy, output_parser_push, protocol_chat_render, protocol_create,
    protocol_destroy, protocol_detokenize, protocol_model_info, protocol_output_parser_create,
    protocol_tokenize,
};

const QWEN38_CONFIG: &str = include_str!("../../../tests/fixtures/qwen38_official_config.json");

mod parser;
const QWEN38_CHAT_TEMPLATE: &str =
    include_str!("../../../tests/fixtures/qwen38_chat_template.jinja");
const QWEN38_TOKENIZER: &str = include_str!("../../../tests/fixtures/qwen38_tokenizer.json");

const EOS_TOKEN_ID: u32 = 2;
const ENDOFTEXT_ID: u32 = 3;
const THINK_CLOSE_ID: u32 = 5;
const DOUBLE_NEWLINE_ID: u32 = 6;
const PLAN_ID: u32 = 7;
const ANSWER_ID: u32 = 8;
const HELLO_ID: u32 = 9;
const WORLD_ID: u32 = 10;

const OPEN_PROMPT: &str = concat!(
    "<|im_start|>system\n",
    "Reasoning effort is set to xhigh. Please think carefully through the task, ",
    "validate key assumptions, consider plausible alternatives, and prioritize ",
    "correctness, consistency, and clarity in the final answer.<|im_end|>\n",
    "<|im_start|>user\nhello<|im_end|>\n",
    "<|im_start|>assistant\n<think>\n"
);
const CLOSED_PROMPT: &str =
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

static NEXT_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

struct TempModelDir {
    path: PathBuf,
}

impl TempModelDir {
    fn empty() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let sequence = NEXT_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "kestrel-model-qwen38-abi-{}-{nanos}-{sequence}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create temp model directory");
        Self { path }
    }

    fn qwen38() -> Self {
        let directory = Self::empty();
        directory.write_raw("tokenizer.json", QWEN38_TOKENIZER);
        directory.write_raw("config.json", QWEN38_CONFIG);
        directory.write_raw(
            "generation_config.json",
            r#"{
                "bos_token_id": 2,
                "do_sample": true,
                "eos_token_id": [2, 3],
                "pad_token_id": 2,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95
            }"#,
        );
        directory.write_raw(
            "tokenizer_config.json",
            r#"{
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|im_end|>",
                "added_tokens_decoder": {
                    "1": {"content": "<|im_start|>"},
                    "2": {"content": "<|im_end|>"},
                    "3": {"content": "<|endoftext|>"}
                }
            }"#,
        );
        directory.write_raw("chat_template.jinja", QWEN38_CHAT_TEMPLATE);
        directory
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn write_raw(&self, file_name: &str, contents: &str) {
        fs::write(self.path.join(file_name), contents).expect("write temp model file");
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct OpenProtocol {
    _dir: TempModelDir,
    _model_dir: CString,
    handle: *mut KestrelModelProtocol,
}

impl OpenProtocol {
    fn new(dir: TempModelDir) -> Self {
        let model_dir = CString::new(dir.path().to_str().expect("utf8 test path")).expect("no NUL");
        let mut args = empty_model_protocol_create_args();
        args.model_dir = model_dir.as_ptr();
        let mut handle: *mut KestrelModelProtocol = null_mut();
        let status = unsafe { protocol_create(null_mut(), &args, &mut handle) };
        assert_eq!(status, KESTREL_OK, "protocol_create failed: {status}");
        assert!(!handle.is_null());
        Self {
            _dir: dir,
            _model_dir: model_dir,
            handle,
        }
    }

    fn handle(&self) -> *mut KestrelModelProtocol {
        self.handle
    }
}

impl Drop for OpenProtocol {
    fn drop(&mut self) {
        assert_eq!(unsafe { protocol_destroy(self.handle) }, KESTREL_OK);
    }
}

fn grow_vec<T: Clone + Default>(data: &mut Vec<T>, required: u64) {
    let required = usize::try_from(required).expect("required length");
    let next = if required > data.len() {
        required
    } else {
        data.len().saturating_add(1)
    };
    data.resize(next, T::default());
}

fn model_info_bytes(handle: *mut KestrelModelProtocol) -> Vec<u8> {
    let mut out = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_model_info(handle, &mut out) },
        KESTREL_ERR_BUFFER_TOO_SMALL
    );
    assert!(out.length > 0);
    let mut data = vec![0u8; usize::try_from(out.length).expect("required length")];
    let mut out = KestrelModelBuffer {
        data: data.as_mut_ptr(),
        capacity: data.len() as u64,
        length: 0,
    };
    assert_eq!(unsafe { protocol_model_info(handle, &mut out) }, KESTREL_OK);
    data.truncate(usize::try_from(out.length).expect("returned length"));
    data
}

fn tokenize_ids(handle: *mut KestrelModelProtocol, text: &str, add_special: bool) -> Vec<u32> {
    let mut args = empty_model_tokenize_args();
    if add_special {
        args.flags = 1;
    }
    args.text = KestrelModelBytes {
        data: text.as_ptr(),
        length: text.len() as u64,
    };
    let mut out = empty_model_token_buffer();
    let status = unsafe { protocol_tokenize(handle, &args, &mut out) };
    assert_eq!(status, KESTREL_ERR_BUFFER_TOO_SMALL);
    let mut data = vec![0u32; usize::try_from(out.length).expect("required length")];
    let mut out = KestrelModelTokenBuffer {
        data: data.as_mut_ptr(),
        capacity: data.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut out) },
        KESTREL_OK
    );
    data.truncate(usize::try_from(out.length).expect("returned length"));
    data
}

fn detokenize_text(
    handle: *mut KestrelModelProtocol,
    tokens: &[u32],
    skip_special: bool,
) -> String {
    let mut args = empty_model_detokenize_args();
    if skip_special {
        args.flags = 1;
    }
    args.tokens = KestrelModelTokenSpan {
        data: if tokens.is_empty() {
            std::ptr::null()
        } else {
            tokens.as_ptr()
        },
        length: tokens.len() as u64,
    };
    let mut out = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    let status = unsafe { protocol_detokenize(handle, &args, &mut out) };
    assert_eq!(status, KESTREL_ERR_BUFFER_TOO_SMALL);
    let mut data = vec![0u8; usize::try_from(out.length).expect("required length")];
    let mut out = KestrelModelBuffer {
        data: data.as_mut_ptr(),
        capacity: data.len() as u64,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_detokenize(handle, &args, &mut out) },
        KESTREL_OK
    );
    data.truncate(usize::try_from(out.length).expect("returned length"));
    String::from_utf8(data).expect("utf8 output")
}

struct ChatRenderCall {
    status: u32,
    tokens: Vec<u32>,
    metadata: Vec<u8>,
    output: KestrelModelChatOutput,
    error: String,
}

fn chat_render_call(handle: *mut KestrelModelProtocol, request: &[u8]) -> ChatRenderCall {
    let mut args = empty_model_chat_args();
    args.request_json = KestrelModelBytes {
        data: if request.is_empty() {
            std::ptr::null()
        } else {
            request.as_ptr()
        },
        length: request.len() as u64,
    };
    let mut token_data: Vec<u32> = Vec::new();
    let mut metadata_data: Vec<u8> = Vec::new();
    let mut error_buf = vec![0u8; 512];
    let mut attempts = 0;
    loop {
        attempts += 1;
        assert!(attempts <= 16, "chat_render buffers did not fit");
        let mut output = empty_model_chat_output();
        output.tokens = KestrelModelTokenBuffer {
            data: if token_data.is_empty() {
                null_mut()
            } else {
                token_data.as_mut_ptr()
            },
            capacity: token_data.len() as u64,
            length: 0,
        };
        output.metadata_json = KestrelModelBuffer {
            data: if metadata_data.is_empty() {
                null_mut()
            } else {
                metadata_data.as_mut_ptr()
            },
            capacity: metadata_data.len() as u64,
            length: 0,
        };
        output.error_text = KestrelModelBuffer {
            data: error_buf.as_mut_ptr(),
            capacity: error_buf.len() as u64,
            length: 0,
        };
        let status = unsafe { protocol_chat_render(handle, &args, &mut output) };
        if status == KESTREL_ERR_BUFFER_TOO_SMALL {
            grow_vec(&mut token_data, output.tokens.length);
            grow_vec(&mut metadata_data, output.metadata_json.length);
            continue;
        }
        if status == KESTREL_OK {
            token_data.truncate(usize::try_from(output.tokens.length).expect("token length"));
            metadata_data
                .truncate(usize::try_from(output.metadata_json.length).expect("meta length"));
        }
        let error_len = usize::try_from(output.error_text.length)
            .unwrap_or(0)
            .min(error_buf.len());
        let error = String::from_utf8_lossy(&error_buf[..error_len])
            .trim_matches('\0')
            .to_string();
        return ChatRenderCall {
            status,
            tokens: token_data,
            metadata: metadata_data,
            output,
            error,
        };
    }
}

fn create_parser(
    handle: *mut KestrelModelProtocol,
    options: &OutputParserOptions,
) -> *mut KestrelModelOutputParser {
    let options_bytes = serde_json::to_vec(options).expect("serialize parser options");
    let mut args = empty_model_parser_args();
    args.options_json = KestrelModelBytes {
        data: options_bytes.as_ptr(),
        length: options_bytes.len() as u64,
    };
    let mut error_buf = vec![0u8; 512];
    let mut error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    let mut parser: *mut KestrelModelOutputParser = null_mut();
    let status =
        unsafe { protocol_output_parser_create(handle, &args, &mut parser, &mut error_text) };
    assert_eq!(
        status,
        KESTREL_OK,
        "parser_create failed: {}",
        String::from_utf8_lossy(&error_buf[..usize::try_from(error_text.length).unwrap_or(0)])
    );
    assert!(!parser.is_null());
    parser
}

struct PushOnce {
    status: u32,
    flags: u32,
    events_length: u64,
    events: Vec<OutputEvent>,
    error: String,
}

fn push_once(
    parser: *mut KestrelModelOutputParser,
    tokens: &[u32],
    final_flush: bool,
    events_capacity: usize,
) -> PushOnce {
    let mut args = empty_model_parser_push_args();
    if final_flush {
        args.flags = 1;
    }
    args.tokens = KestrelModelTokenSpan {
        data: if tokens.is_empty() {
            std::ptr::null()
        } else {
            tokens.as_ptr()
        },
        length: tokens.len() as u64,
    };
    let mut events_data = vec![0u8; events_capacity];
    let mut error_buf = vec![0u8; 512];
    let mut out = empty_model_parser_output();
    out.events_json = KestrelModelBuffer {
        data: if events_data.is_empty() {
            null_mut()
        } else {
            events_data.as_mut_ptr()
        },
        capacity: events_data.len() as u64,
        length: 0,
    };
    out.error_text = KestrelModelBuffer {
        data: error_buf.as_mut_ptr(),
        capacity: error_buf.len() as u64,
        length: 0,
    };
    let status = unsafe { output_parser_push(parser, &args, &mut out) };
    let error_len = usize::try_from(out.error_text.length)
        .unwrap_or(0)
        .min(error_buf.len());
    let error = String::from_utf8_lossy(&error_buf[..error_len])
        .trim_matches('\0')
        .to_string();
    let events = if status == KESTREL_OK {
        events_data.truncate(usize::try_from(out.events_json.length).expect("events length"));
        serde_json::from_slice(&events_data).expect("valid events JSON")
    } else {
        Vec::new()
    };
    PushOnce {
        status,
        flags: out.flags,
        events_length: out.events_json.length,
        events,
        error,
    }
}

fn push_parser(
    parser: *mut KestrelModelOutputParser,
    tokens: &[u32],
    final_flush: bool,
) -> PushOnce {
    let mut capacity = 0usize;
    for _ in 0..16 {
        let pushed = push_once(parser, tokens, final_flush, capacity);
        if pushed.status == KESTREL_ERR_BUFFER_TOO_SMALL {
            capacity = usize::try_from(pushed.events_length).expect("events length");
            continue;
        }
        return pushed;
    }
    panic!("parser push buffers did not fit");
}

#[test]
fn qwen38_official_config_fixture_parses_as_qwen4_exp_family() {
    let dir = TempModelDir::qwen38();
    let config = Qwen4TextConfig::from_dir(dir.path()).expect("parse Qwen3.8 config fixture");
    assert!(config.nested);
    assert_eq!(config.tensor_prefix(), "model.language_model.");
    assert_eq!(config.hidden_size, 2560);
    assert_eq!(config.num_hidden_layers, 48);
    assert_eq!(config.vocab_size, 248_320);
    assert_eq!(config.max_position_embeddings, 262_144);
    assert_eq!(config.eos_token_id, 248_044);

    let mut value: Value = serde_json::from_str(QWEN38_CONFIG).expect("fixture JSON");
    value["text_config"]
        .as_object_mut()
        .expect("nested text_config")
        .remove("eos_token_id");
    value
        .as_object_mut()
        .expect("config object")
        .remove("eos_token_id");
    dir.write_raw("config.json", &value.to_string());
    let fallback = Qwen4TextConfig::from_dir(dir.path()).expect("generation_config fallback");
    assert_eq!(fallback.eos_token_id, EOS_TOKEN_ID);
    assert_eq!(fallback.hidden_size, 2560);
}

#[test]
fn protocol_create_validates_args_options_and_load_errors() {
    let dir = TempModelDir::qwen38();
    let model_dir = CString::new(dir.path().to_str().expect("utf8 path")).expect("no NUL");
    let mut handle: *mut KestrelModelProtocol = std::ptr::dangling_mut();

    assert_eq!(
        unsafe { protocol_create(null_mut(), null_mut(), null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { protocol_create(null_mut(), null_mut(), &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());
    assert_eq!(
        unsafe { protocol_destroy(null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut args = empty_model_protocol_create_args();
    args.model_dir = model_dir.as_ptr();
    args.struct_size = 31;
    let mut handle: *mut KestrelModelProtocol = null_mut();
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    args.struct_size = std::mem::size_of::<KestrelModelProtocolCreateArgs>() as u32;
    args.flags = 1;
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );
    assert!(handle.is_null());

    args.flags = 0;
    args.model_dir = std::ptr::null();
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );

    args.model_dir = model_dir.as_ptr();
    for invalid in [&b"[]"[..], b"{bad", b"[]"] {
        args.options_json = KestrelModelBytes {
            data: invalid.as_ptr(),
            length: invalid.len() as u64,
        };
        assert_eq!(
            unsafe { protocol_create(null_mut(), &args, &mut handle) },
            KESTREL_ERR_INVALID_ARG,
            "invalid options must fail: {:?}",
            String::from_utf8_lossy(invalid)
        );
    }
    args.options_json = KestrelModelBytes {
        data: std::ptr::null(),
        length: 3,
    };
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INVALID_ARG
    );

    let options = b"{\"generic\": true}";
    args.options_json = KestrelModelBytes {
        data: options.as_ptr(),
        length: options.len() as u64,
    };
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_OK
    );
    assert!(!handle.is_null());
    assert_eq!(unsafe { protocol_destroy(handle) }, KESTREL_OK);

    let missing = CString::new(
        dir.path()
            .join("missing")
            .to_str()
            .expect("utf8 missing path"),
    )
    .expect("no NUL");
    let mut args = empty_model_protocol_create_args();
    args.model_dir = missing.as_ptr();
    let mut handle: *mut KestrelModelProtocol = null_mut();
    assert_eq!(
        unsafe { protocol_create(null_mut(), &args, &mut handle) },
        KESTREL_ERR_INTERNAL
    );
    assert!(handle.is_null());
}

#[test]
fn protocol_model_info_and_tokenizer_roundtrip_over_abi() {
    let open = OpenProtocol::new(TempModelDir::qwen38());
    let handle = open.handle();
    let bytes = model_info_bytes(handle);
    let info: ModelInfo = serde_json::from_slice(&bytes).expect("model info JSON");
    assert_eq!(info.model_family, "qwen4_exp");
    assert_eq!(info.architecture, "Qwen4ExpForConditionalGeneration");
    assert_eq!(info.vocab_size, 248_320);
    assert_eq!(info.context_length, 262_144);
    assert_eq!(info.defaults.temperature, Some(1.0));
    assert_eq!(info.defaults.top_p, Some(0.95));
    assert_eq!(info.defaults.top_k, Some(20));
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID, ENDOFTEXT_ID]);
    assert!(info.stop_strings.is_empty());
    assert_eq!(
        info.capabilities,
        vec!["tokenizer", "chat", "tools", "reasoning", "streaming"]
    );

    assert_eq!(
        tokenize_ids(handle, "hello world", false),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        tokenize_ids(handle, "hello world", true),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        detokenize_text(handle, &[HELLO_ID, WORLD_ID], true),
        "helloworld"
    );
    let kept = detokenize_text(handle, &[1, HELLO_ID, 2], false);
    assert!(kept.contains("<|im_start|>"));
    assert!(kept.contains("hello"));
    assert!(kept.contains("<|im_end|>"));
    assert_eq!(detokenize_text(handle, &[1, HELLO_ID, 2], true), "hello");

    let mut args = empty_model_tokenize_args();
    args.text = KestrelModelBytes {
        data: "hello".as_ptr(),
        length: 5,
    };
    args.flags = 2;
    let mut tokens = empty_model_token_buffer();
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_ERR_INVALID_ARG
    );
    args.flags = 0;
    args.text = KestrelModelBytes {
        data: std::ptr::null(),
        length: 4,
    };
    assert_eq!(
        unsafe { protocol_tokenize(handle, &args, &mut tokens) },
        KESTREL_ERR_INVALID_ARG
    );

    let mut detok = empty_model_detokenize_args();
    let token = [HELLO_ID];
    detok.tokens = KestrelModelTokenSpan {
        data: token.as_ptr(),
        length: 1,
    };
    detok.flags = 2;
    let mut out = KestrelModelBuffer {
        data: null_mut(),
        capacity: 0,
        length: 0,
    };
    assert_eq!(
        unsafe { protocol_detokenize(handle, &detok, &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { protocol_model_info(null_mut(), &mut out) },
        KESTREL_ERR_INVALID_ARG
    );
    assert_eq!(
        unsafe { protocol_model_info(handle, null_mut()) },
        KESTREL_ERR_INVALID_ARG
    );
}

#[test]
fn chat_render_reports_both_lengths_without_partial_writes() {
    let open = OpenProtocol::new(TempModelDir::qwen38());
    let request = br#"{"messages":[{"role":"user","content":"hello"}]}"#;
    let rendered = chat_render_call(open.handle(), request);
    assert_eq!(rendered.status, KESTREL_OK);
    assert!(!rendered.tokens.is_empty() && !rendered.metadata.is_empty());
    let mut args = empty_model_chat_args();
    args.request_json = KestrelModelBytes {
        data: request.as_ptr(),
        length: request.len() as u64,
    };
    for short_tokens in [false, true] {
        let mut tokens = vec![u32::MAX; rendered.tokens.len()];
        let mut metadata = vec![0xff; rendered.metadata.len()];
        let mut output = empty_model_chat_output();
        output.tokens.data = tokens.as_mut_ptr();
        output.tokens.capacity = tokens.len() as u64 - u64::from(short_tokens);
        output.metadata_json.data = metadata.as_mut_ptr();
        output.metadata_json.capacity = metadata.len() as u64 - u64::from(!short_tokens);
        let status = unsafe { protocol_chat_render(open.handle(), &args, &mut output) };
        assert_eq!(status, KESTREL_ERR_BUFFER_TOO_SMALL);
        assert_eq!(output.tokens.length, tokens.len() as u64);
        assert_eq!(output.metadata_json.length, metadata.len() as u64);
        assert!(tokens.iter().all(|&token| token == u32::MAX));
        assert!(metadata.iter().all(|&byte| byte == 0xff));
    }
}

#[test]
fn protocol_chat_render_uses_qwen38_template_defaults_stops_and_budget() {
    let open = OpenProtocol::new(TempModelDir::qwen38());
    let handle = open.handle();
    let open_request = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "thinking_token_budget": 4
    }))
    .expect("serialize open request");
    let rendered = chat_render_call(handle, &open_request);
    assert_eq!(rendered.status, KESTREL_OK, "error: {}", rendered.error);
    assert_eq!(rendered.tokens, tokenize_ids(handle, OPEN_PROMPT, false));
    assert_eq!(rendered.output.flags & 1, 1);
    assert_eq!(rendered.output.thinking_budget_max, 4);
    assert_eq!(rendered.output.thinking_close_token_id, THINK_CLOSE_ID);
    let metadata: ChatRenderMetadata =
        serde_json::from_slice(&rendered.metadata).expect("metadata JSON");
    assert_eq!(metadata.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(metadata.stop_strings.is_empty());
    assert!(rendered.error.is_empty());

    let closed_request = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": false}
    }))
    .expect("serialize closed request");
    let rendered = chat_render_call(handle, &closed_request);
    assert_eq!(rendered.status, KESTREL_OK, "error: {}", rendered.error);
    assert_eq!(rendered.tokens, tokenize_ids(handle, CLOSED_PROMPT, false));
    assert_eq!(rendered.output.flags & 1, 0);
    assert_eq!(rendered.output.thinking_budget_max, 0);
    let metadata: ChatRenderMetadata =
        serde_json::from_slice(&rendered.metadata).expect("metadata JSON");
    assert_eq!(metadata.stop_token_ids, vec![EOS_TOKEN_ID]);

    let conflict = serde_json::to_vec(&json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "off"}
    }))
    .expect("serialize conflicting request");
    let rejected = chat_render_call(handle, &conflict);
    assert_eq!(rejected.status, KESTREL_ERR_INVALID_ARG);
    assert!(rejected.error.contains("conflicting"), "{}", rejected.error);
    assert!(rejected.tokens.is_empty());

    let malformed = chat_render_call(handle, b"{not json");
    assert_eq!(malformed.status, KESTREL_ERR_INVALID_ARG);
    assert!(
        malformed.error.contains("request_json"),
        "{}",
        malformed.error
    );
    let not_object = chat_render_call(handle, b"[]");
    assert_eq!(not_object.status, KESTREL_ERR_INVALID_ARG);
    assert!(
        not_object.error.contains("JSON object"),
        "{}",
        not_object.error
    );
    let empty = chat_render_call(handle, &[]);
    assert_eq!(empty.status, KESTREL_ERR_INVALID_ARG);
    assert!(empty.error.contains("JSON object"), "{}", empty.error);
}
