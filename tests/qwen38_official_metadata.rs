// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Env-gated validation against the real Qwen/Qwen3.8-Flash-Next metadata.
//!
//! Set `KESTREL_TEST_META_DIR` and/or `KESTREL_TEST_TOKENIZER_DIR` to a directory
//! containing `config.json`, `generation_config.json`, `tokenizer_config.json`,
//! `chat_template.jinja` and `tokenizer.json` (for example the downloaded
//! `qwen38-meta` directory). The test skips cleanly when the variables are
//! unset or required files are missing. The package test additionally uses
//! `KESTREL_MODEL_PACKAGE_PATH` or the workspace debug `kestrel_model_qwen38`
//! library (skipping cleanly when the staged/loadable package is unavailable).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::ModelPackage;
use kestrel_model_protocol::{
    ChatRenderResult, ModelProtocol, OutputEvent, OutputParserOptions, ParserMode, ProtocolError,
    ProtocolErrorKind,
};
use kestrel_model_qwen4::protocol::Qwen4Protocol;
use kestrel_model_qwen4::qwen4::{Qwen4LayerKind, Qwen4TextConfig};
use serde_json::{Map, Value, json};

mod vision_support;

const META_ENV: &str = "KESTREL_TEST_META_DIR";
const TOKENIZER_ENV: &str = "KESTREL_TEST_TOKENIZER_DIR";
const PACKAGE_ENV: &str = "KESTREL_MODEL_PACKAGE_PATH";

const EXPECTED_FILES: [&str; 5] = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "tokenizer.json",
];

const IM_START_ID: u32 = 248045;
const IM_END_ID: u32 = 248046;
const ENDOFTEXT_ID: u32 = 248044;
const VISION_START_ID: u32 = 248053;
const TOOL_CALL_OPEN_ID: u32 = 248058;
const TOOL_CALL_CLOSE_ID: u32 = 248059;
const THINK_OPEN_ID: u32 = 248068;
const THINK_CLOSE_ID: u32 = 248069;

const XHIGH_INSTRUCTION: &str = concat!(
    "Reasoning effort is set to xhigh. Please think carefully through the task, ",
    "validate key assumptions, consider plausible alternatives, and prioritize ",
    "correctness, consistency, and clarity in the final answer."
);
const LOW_INSTRUCTION: &str = concat!(
    "Reasoning effort is set to low. Keep your thinking brief and focused, ",
    "moving directly to the conclusion without unnecessary elaboration."
);

const MODEL_MANIFEST: &str = include_str!("../model.json");
const PACKAGE_NAME: &str = "kestrel-model-qwen38";
const PACKAGE_VERSION: &str = "1.0.0";
const MODEL_FAMILY: &str = "qwen4_exp";
const ARCHITECTURE: &str = "Qwen4ExpForConditionalGeneration";
const LIBRARY_NAME: &str = if cfg!(target_os = "windows") {
    "kestrel_model_qwen38.dll"
} else if cfg!(target_os = "macos") {
    "libkestrel_model_qwen38.dylib"
} else {
    "libkestrel_model_qwen38.so"
};

static NEXT_DIRECTORY_ID: AtomicU64 = AtomicU64::new(0);

fn unique_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let sequence = NEXT_DIRECTORY_ID.fetch_add(1, Ordering::Relaxed);
    let path = env::temp_dir().join(format!(
        "{prefix}-{}-{nanos}-{sequence}",
        std::process::id()
    ));
    fs::create_dir_all(&path).expect("create temporary directory");
    path
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        Self {
            path: unique_dir(prefix),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn metadata_dir() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    for key in [META_ENV, TOKENIZER_ENV] {
        if let Some(value) = env::var_os(key).filter(|value| !value.is_empty()) {
            let path = PathBuf::from(value);
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        }
    }
    if candidates.is_empty() {
        eprintln!(
            "skipping Qwen3.8 official metadata test: neither {META_ENV} nor {TOKENIZER_ENV} is set"
        );
        return None;
    }
    for candidate in candidates {
        let missing: Vec<&str> = EXPECTED_FILES
            .iter()
            .copied()
            .filter(|name| !candidate.join(name).is_file())
            .collect();
        if missing.is_empty() {
            return Some(candidate);
        }
        eprintln!(
            "skipping Qwen3.8 official metadata candidate {}: missing {}",
            candidate.display(),
            missing.join(", ")
        );
    }
    None
}

fn load_protocol(dir: &Path) -> Qwen4Protocol {
    Qwen4Protocol::new(dir).expect("load Qwen4 protocol from real Qwen3.8 metadata")
}

fn shared_protocol(dir: &Path) -> &'static Qwen4Protocol {
    static PROTOCOL: OnceLock<Qwen4Protocol> = OnceLock::new();
    PROTOCOL.get_or_init(|| load_protocol(dir))
}

fn render(protocol: &Qwen4Protocol, payload: Value) -> Result<ChatRenderResult, ProtocolError> {
    protocol.chat_render(payload.as_object().expect("chat request object"))
}

fn aggregate_events(events: &[OutputEvent]) -> (Option<String>, String, usize) {
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls = 0usize;
    for event in events {
        match event {
            OutputEvent::Reasoning { text } => reasoning.push_str(text),
            OutputEvent::Content { text } => content.push_str(text),
            OutputEvent::ToolCalls { calls } => tool_calls += calls.len(),
        }
    }
    (
        (!reasoning.is_empty()).then_some(reasoning),
        content,
        tool_calls,
    )
}

fn sample_tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    }])
}

#[test]
fn qwen38_official_metadata_config_tokenizer_template_and_parser() {
    let Some(dir) = metadata_dir() else {
        return;
    };

    let config = Qwen4TextConfig::from_dir(&dir).expect("parse real Qwen3.8 config.json");
    assert!(config.nested);
    assert_eq!(config.tensor_prefix(), "model.language_model.");
    assert_eq!(config.vocab_size, 248_320);
    assert_eq!(config.hidden_size, 2560);
    assert_eq!(config.num_hidden_layers, 48);
    assert_eq!(config.num_attention_heads, 24);
    assert_eq!(config.num_key_value_heads, 2);
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.max_position_embeddings, 262_144);
    assert_eq!(config.num_experts, 512);
    assert_eq!(config.num_experts_per_tok, 10);
    assert_eq!(config.linear_num_value_heads, 48);
    assert_eq!(config.indexer_head_dim, 128);
    assert_eq!(config.indexer_budget, 2048);
    assert_eq!(config.ple_layer_ids, vec![2]);
    assert_eq!(config.eos_token_id, ENDOFTEXT_ID);
    assert_eq!(
        config
            .layer_types
            .iter()
            .filter(|kind| matches!(kind, Qwen4LayerKind::IndexedAttention))
            .count(),
        12
    );
    vision_support::assert_official_vision_config(&config);

    let generation: Value = serde_json::from_slice(
        &fs::read(dir.join("generation_config.json")).expect("read generation_config.json"),
    )
    .expect("parse generation_config.json");
    assert_eq!(
        generation.get("eos_token_id"),
        Some(&json!([IM_END_ID, ENDOFTEXT_ID]))
    );
    assert_eq!(generation.get("temperature"), Some(&json!(1.0)));
    assert_eq!(generation.get("top_p"), Some(&json!(0.95)));
    assert_eq!(generation.get("top_k"), Some(&json!(20)));

    // Official text_config carries eos_token_id=248044; removing it must fall
    // back to generation_config.json's first eos_token_id=248046.
    let fallback_dir = TempDir::new("kestrel-qwen38-eos-fallback");
    let mut stripped: Value =
        serde_json::from_slice(&fs::read(dir.join("config.json")).expect("read config.json"))
            .expect("parse config.json");
    stripped
        .get_mut("text_config")
        .and_then(Value::as_object_mut)
        .expect("nested text_config")
        .remove("eos_token_id");
    stripped
        .as_object_mut()
        .expect("config object")
        .remove("eos_token_id");
    fs::write(
        fallback_dir.path().join("config.json"),
        serde_json::to_vec(&stripped).expect("serialize stripped config"),
    )
    .expect("write stripped config");
    fs::copy(
        dir.join("generation_config.json"),
        fallback_dir.path().join("generation_config.json"),
    )
    .expect("copy generation_config.json");
    let fallback = Qwen4TextConfig::from_dir(fallback_dir.path())
        .expect("parse config with generation_config eos fallback");
    assert_eq!(fallback.eos_token_id, IM_END_ID);

    let protocol = shared_protocol(&dir);
    let info = protocol.info().expect("protocol model info");
    assert_eq!(info.model_family, MODEL_FAMILY);
    assert_eq!(info.architecture, ARCHITECTURE);
    assert_eq!(info.vocab_size, 248_320);
    assert_eq!(info.context_length, 262_144);
    assert_eq!(info.defaults.temperature, Some(1.0));
    assert_eq!(info.defaults.top_p, Some(0.95));
    assert_eq!(info.defaults.top_k, Some(20));
    assert!(info.stop_token_ids.contains(&IM_END_ID));
    assert!(info.stop_token_ids.contains(&ENDOFTEXT_ID));
    assert!(info.stop_strings.is_empty());
    assert_eq!(
        info.capabilities,
        vision_support::expected_capabilities(&dir)
    );
    assert_eq!(protocol.generation_defaults().temperature, Some(1.0));
    assert_eq!(protocol.generation_defaults().top_p, Some(0.95));
    assert_eq!(protocol.generation_defaults().top_k, Some(20));
    let tokenizer_eos = protocol.tokenizer().eos_token_ids();
    assert!(tokenizer_eos.contains(&IM_END_ID));
    assert!(tokenizer_eos.contains(&ENDOFTEXT_ID));

    let tokenizer_config: Value = serde_json::from_slice(
        &fs::read(dir.join("tokenizer_config.json")).expect("read tokenizer_config.json"),
    )
    .expect("parse tokenizer_config.json");
    let decoder = tokenizer_config
        .get("added_tokens_decoder")
        .and_then(Value::as_object)
        .expect("added_tokens_decoder object");
    for (token, id) in [
        ("<|im_start|>", IM_START_ID),
        ("<|im_end|>", IM_END_ID),
        ("<|endoftext|>", ENDOFTEXT_ID),
        ("<|vision_start|>", VISION_START_ID),
        ("<tool_call>", TOOL_CALL_OPEN_ID),
        ("</tool_call>", TOOL_CALL_CLOSE_ID),
        ("<think>", THINK_OPEN_ID),
        ("</think>", THINK_CLOSE_ID),
    ] {
        let entry = decoder
            .get(&id.to_string())
            .unwrap_or_else(|| panic!("added_tokens_decoder missing {id} for {token}"));
        assert_eq!(
            entry.get("content").and_then(Value::as_str),
            Some(token),
            "added_tokens_decoder content for {id}"
        );
        assert_eq!(
            protocol.tokenizer().token_id(token),
            Some(id),
            "tokenizer token id for {token}"
        );
        assert_eq!(
            protocol
                .tokenize(token, false)
                .expect("tokenize added token"),
            vec![id],
            "protocol tokenize for {token}"
        );
    }

    let hello = protocol.tokenize("hello", false).expect("tokenize hello");
    assert!(!hello.is_empty());
    assert_eq!(
        hello,
        protocol
            .tokenize("hello", false)
            .expect("tokenize hello again")
    );
    assert!(
        hello.iter().all(|&id| id < 248_320),
        "hello token ids out of vocab range"
    );
    assert_eq!(
        protocol.detokenize(&hello, true).expect("detokenize hello"),
        "hello"
    );

    for text in [
        "Hello, world! The quick brown fox jumps over 13 lazy dogs.",
        "你好，世界！今天天气很好，我们去公园散步吧。",
        "こんにちは 🌍 café naïve 中文测试 🚀",
        "fn main() {\n    let x = vec![1, 2, 3];\n    println!(\"sum = {}\", x.iter().sum::<i32>());\n}\n",
        "<tool_call>\n<function=lookup>\n<parameter=q>\nhello world\n</parameter>\n</function>\n</tool_call>",
    ] {
        let tokens = protocol
            .tokenize(text, false)
            .unwrap_or_else(|error| panic!("tokenize {text:?}: {error}"));
        assert!(!tokens.is_empty(), "empty tokens for {text:?}");
        assert!(
            tokens.iter().all(|&id| id < 248_320),
            "token id out of vocab for {text:?}"
        );
        assert_eq!(
            protocol
                .detokenize(&tokens, false)
                .unwrap_or_else(|error| panic!("detokenize {text:?}: {error}")),
            text,
            "roundtrip mismatch for {text:?}"
        );
    }

    let special = "<|im_start|>hello<|im_end|>";
    let special_tokens = protocol
        .tokenize(special, false)
        .expect("tokenize special prompt");
    assert_eq!(special_tokens.first(), Some(&IM_START_ID));
    assert!(special_tokens.contains(&IM_END_ID));
    assert_eq!(
        protocol
            .tokenize(special, true)
            .expect("tokenize special prompt with add_special"),
        special_tokens
    );
    assert_eq!(
        protocol
            .detokenize(&special_tokens, false)
            .expect("detokenize keeping special"),
        special
    );
    assert_eq!(
        protocol
            .detokenize(&special_tokens, true)
            .expect("detokenize skipping special"),
        "hello"
    );

    let expected_open = format!(
        "<|im_start|>system\n{XHIGH_INSTRUCTION}<|im_end|>\n\
         <|im_start|>user\nhello<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    );
    let open = render(
        protocol,
        json!({"messages": [{"role": "user", "content": "hello"}]}),
    )
    .expect("render default open-thinking prompt");
    assert!(open.open_thinking);
    assert_eq!(
        open.tokens,
        protocol
            .tokenize(&expected_open, false)
            .expect("tokenize expected open prompt")
    );
    assert_eq!(open.tokens.first(), Some(&IM_START_ID));
    assert!(open.tokens.contains(&IM_END_ID));
    assert!(open.tokens.contains(&THINK_OPEN_ID));
    assert_eq!(open.thinking_budget_max, None);
    assert_eq!(open.thinking_close_token_id, None);
    assert_eq!(open.stop_token_ids, vec![IM_END_ID]);
    assert!(open.stop_strings.is_empty());

    let budgeted = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "thinking_token_budget": 64
        }),
    )
    .expect("render open-thinking prompt with budget");
    assert_eq!(budgeted.tokens, open.tokens);
    assert_eq!(budgeted.thinking_budget_max, Some(64));
    assert_eq!(budgeted.thinking_close_token_id, Some(THINK_CLOSE_ID));

    let expected_closed = "<|im_start|>user\nhello<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n\n";
    let closed = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": false}
        }),
    )
    .expect("render closed-thinking prompt");
    assert!(!closed.open_thinking);
    assert_eq!(
        closed.tokens,
        protocol
            .tokenize(expected_closed, false)
            .expect("tokenize expected closed prompt")
    );
    assert_eq!(closed.thinking_budget_max, None);
    assert_eq!(closed.thinking_close_token_id, None);
    assert_eq!(closed.stop_token_ids, vec![IM_END_ID]);

    let expected_low = format!(
        "<|im_start|>system\n{LOW_INSTRUCTION}<|im_end|>\n\
         <|im_start|>user\nhello<|im_end|>\n\
         <|im_start|>assistant\n<think>\n"
    );
    let low = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }),
    )
    .expect("render low reasoning effort");
    assert!(low.open_thinking);
    assert_eq!(
        low.tokens,
        protocol
            .tokenize(&expected_low, false)
            .expect("tokenize expected low prompt")
    );
    let xhigh = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"reasoning_effort": "xhigh"}
        }),
    )
    .expect("render xhigh reasoning effort");
    assert_eq!(xhigh.tokens, open.tokens);

    let medium = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "medium"
        }),
    )
    .expect("render medium reasoning effort");
    assert!(medium.open_thinking);
    assert_eq!(
        medium.tokens,
        protocol
            .tokenize(
                "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n",
                false
            )
            .expect("tokenize expected medium prompt")
    );
    let high_error = render(
        protocol,
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "reasoning_effort": "high"
        }),
    )
    .expect_err("official Qwen3.8 template rejects reasoning_effort=high");
    assert_eq!(high_error.kind, ProtocolErrorKind::InvalidArgument);
    assert!(
        high_error
            .message
            .contains("Unexpected reasoning effort high"),
        "unexpected high error: {}",
        high_error.message
    );

    let tool_render = render(
        protocol,
        json!({
            "messages": [
                {"role": "user", "content": "What is the weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Checking the weather tool.",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": {"city": "Paris"}}
                    }]
                },
                {"role": "tool", "content": "{\"temperature\":21}", "tool_call_id": "call_1"},
                {"role": "user", "content": "Thanks, and in Tokyo?"}
            ],
            "tools": sample_tools()
        }),
    )
    .expect("render tools and message history");
    assert!(tool_render.open_thinking);
    let prompt_text = protocol
        .detokenize(&tool_render.tokens, false)
        .expect("decode rendered tool prompt");
    assert!(prompt_text.contains("# Tools"), "{prompt_text}");
    assert!(prompt_text.contains("<tools>"), "{prompt_text}");
    assert!(prompt_text.contains("</tools>"), "{prompt_text}");
    assert!(prompt_text.contains("get_weather"), "{prompt_text}");
    assert!(
        prompt_text.contains("Checking the weather tool."),
        "{prompt_text}"
    );
    assert!(
        prompt_text.contains("<tool_call>\n<function=get_weather>"),
        "{prompt_text}"
    );
    assert!(
        prompt_text.contains("<parameter=city>\nParis\n</parameter>"),
        "{prompt_text}"
    );
    assert!(
        prompt_text.contains("<tool_response>\n{\"temperature\":21}\n</tool_response>"),
        "{prompt_text}"
    );
    assert!(
        prompt_text.contains("<|im_start|>user\nThanks, and in Tokyo?<|im_end|>"),
        "{prompt_text}"
    );
    assert!(
        prompt_text.ends_with("<|im_start|>assistant\n<think>\n"),
        "{prompt_text}"
    );
    assert!(tool_render.stop_token_ids.contains(&IM_END_ID));

    let generated_text = "plan</think>\n\nanswer";
    let generated_tokens = protocol
        .tokenize(generated_text, false)
        .expect("tokenize generated reasoning answer");
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: info.stop_token_ids.clone(),
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create output parser");
    let mut events = Vec::new();
    for &token in &generated_tokens {
        let out = parser.push(&[token], false).expect("push generated token");
        assert!(!out.stopped);
        events.extend(out.events);
    }
    let out = parser.push(&[], true).expect("final flush");
    assert!(!out.stopped);
    events.extend(out.events);
    let (reasoning, content, tool_calls) = aggregate_events(&events);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "answer");
    assert_eq!(tool_calls, 0);
}

struct PackageFixture {
    path: PathBuf,
    cleanup: Option<PathBuf>,
}

impl Drop for PackageFixture {
    fn drop(&mut self) {
        if let Some(path) = &self.cleanup {
            let _ = fs::remove_dir_all(path);
        }
    }
}

fn package_fixture() -> Option<PackageFixture> {
    if let Some(path) = env::var_os(PACKAGE_ENV).filter(|value| !value.is_empty()) {
        return Some(PackageFixture {
            path: PathBuf::from(path),
            cleanup: None,
        });
    }
    let debug_dir = match env::var_os("CARGO_TARGET_DIR") {
        Some(target_dir) => PathBuf::from(target_dir).join("debug"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target")
            .join("debug"),
    };
    let library = debug_dir.join(LIBRARY_NAME);
    if !library.is_file() {
        eprintln!(
            "skipping Qwen3.8 package protocol real-metadata check: {} not found; build with `cargo build -p kestrel-model-qwen38` or set {PACKAGE_ENV}",
            library.display()
        );
        return None;
    }
    let staging = unique_dir("kestrel-model-qwen38-official-package");
    fs::write(staging.join("model.json"), MODEL_MANIFEST).expect("write package manifest");
    fs::copy(&library, staging.join(LIBRARY_NAME)).expect("copy package library");
    Some(PackageFixture {
        path: staging.clone(),
        cleanup: Some(staging),
    })
}

#[test]
fn qwen38_official_metadata_standalone_package_protocol_matches_static() {
    let Some(dir) = metadata_dir() else {
        return;
    };
    let Some(fixture) = package_fixture() else {
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Qwen3.8 model package");
    let metadata = package.metadata();
    assert_eq!(metadata.name, PACKAGE_NAME);
    assert_eq!(metadata.package_version, PACKAGE_VERSION);
    assert_eq!(metadata.abi_major, 1);
    assert_eq!(metadata.abi_minor, 0);
    assert_eq!(metadata.model_family, MODEL_FAMILY);
    assert_eq!(metadata.architecture, ARCHITECTURE);

    let static_protocol = shared_protocol(&dir);
    let protocol = package
        .create_protocol(&dir, Some(&json!({})))
        .expect("create package protocol on real Qwen3.8 metadata");
    assert_eq!(
        protocol.info().expect("package info"),
        static_protocol.info().expect("static info")
    );
    let package_info = protocol.info().expect("package info");
    assert_eq!(package_info.model_family, MODEL_FAMILY);
    assert_eq!(package_info.architecture, ARCHITECTURE);

    for text in [
        "hello",
        "<|im_start|>hello<|im_end|>",
        "你好，世界！ café 🌍",
        "<tool_call>\n<function=lookup>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>",
    ] {
        for add_special in [false, true] {
            assert_eq!(
                protocol
                    .tokenize(text, add_special)
                    .expect("package tokenize"),
                static_protocol
                    .tokenize(text, add_special)
                    .expect("static tokenize"),
                "tokenize mismatch for {text:?} add_special={add_special}"
            );
        }
        let tokens = protocol.tokenize(text, false).expect("package tokenize");
        assert_eq!(
            protocol
                .detokenize(&tokens, false)
                .expect("package detokenize"),
            static_protocol
                .detokenize(&tokens, false)
                .expect("static detokenize")
        );
    }

    for request in [
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "thinking_token_budget": 64
        }),
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": false}
        }),
        json!({
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }),
    ] {
        let request = request.as_object().expect("request object");
        assert_eq!(
            protocol.chat_render(request).expect("package chat_render"),
            static_protocol
                .chat_render(request)
                .expect("static chat_render"),
            "chat_render mismatch for {request:?}"
        );
    }

    let generated_text = "plan</think>\n\nanswer";
    let tokens = protocol
        .tokenize(generated_text, false)
        .expect("package tokenize answer");
    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: None,
        stop_token_ids: package_info.stop_token_ids.clone(),
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("package create output parser");
    let mut events = Vec::new();
    for &token in &tokens {
        let out = parser.push(&[token], false).expect("package push token");
        assert!(!out.stopped);
        events.extend(out.events);
    }
    let out = parser.push(&[], true).expect("package final flush");
    assert!(!out.stopped);
    events.extend(out.events);
    let (reasoning, content, tool_calls) = aggregate_events(&events);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "answer");
    assert_eq!(tool_calls, 0);

    let mut tool_chat: Map<String, Value> = Map::new();
    tool_chat.insert(
        "messages".to_string(),
        json!([{"role": "user", "content": "get weather"}]),
    );
    tool_chat.insert("tools".to_string(), sample_tools());
    let tool_options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: true,
        request: Some(tool_chat),
        stop_token_ids: package_info.stop_token_ids.clone(),
        stop_strings: Vec::new(),
    };
    let tool_output = concat!(
        "plan</think>\n\n",
        "<tool_call>\n<function=get_weather>\n",
        "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>"
    );
    let tool_tokens = protocol
        .tokenize(tool_output, false)
        .expect("package tokenize tool call");
    let mut parser = protocol
        .create_output_parser(&tool_options)
        .expect("package create tool parser");
    let mut events = Vec::new();
    for &token in &tool_tokens {
        let out = parser
            .push(&[token], false)
            .expect("package push tool token");
        events.extend(out.events);
    }
    let out = parser.push(&[], true).expect("package tool final flush");
    events.extend(out.events);
    let (reasoning, content, tool_calls) = aggregate_events(&events);
    assert_eq!(reasoning.as_deref(), Some("plan"));
    assert_eq!(content, "");
    assert_eq!(tool_calls, 1);
}
