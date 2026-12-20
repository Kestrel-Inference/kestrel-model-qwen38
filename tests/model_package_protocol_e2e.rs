// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_backend::{BackendError, ModelCreateConfig, ModelPackage};
use kestrel_model_abi::{
    KESTREL_ERR_INVALID_ARG, KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
    KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING,
    KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS, KESTREL_MODEL_CAP_VISION,
};
use kestrel_model_protocol::{ModelProtocol, OutputEvent, OutputParserOptions, ParserMode};
use serde_json::json;

const QWEN38_CONFIG: &str = include_str!("fixtures/qwen38_official_config.json");
const QWEN38_CHAT_TEMPLATE: &str = include_str!("fixtures/qwen38_chat_template.jinja");
const QWEN38_TOKENIZER: &str = include_str!("fixtures/qwen38_tokenizer.json");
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

const EOS_TOKEN_ID: u32 = 2;
const ENDOFTEXT_ID: u32 = 3;
const THINK_CLOSE_ID: u32 = 5;
const DOUBLE_NEWLINE_ID: u32 = 6;
const PLAN_ID: u32 = 7;
const ANSWER_ID: u32 = 8;
const HELLO_ID: u32 = 9;
const WORLD_ID: u32 = 10;

const OPEN_PROMPT: &str = r#"<|im_start|>system
Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.<|im_end|>
<|im_start|>user
hello<|im_end|>
<|im_start|>assistant
<think>
"#;
const CLOSED_PROMPT: &str = r#"<|im_start|>user
hello<|im_end|>
<|im_start|>assistant
<think>

</think>

"#;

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
    fs::create_dir_all(&path).expect("create temp directory");
    path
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
    if let Some(path) = env::var_os("KESTREL_MODEL_PACKAGE_PATH").filter(|value| !value.is_empty())
    {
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
            "skipping Qwen3.8 model package e2e: {} not found; build with `cargo build -p kestrel-model-qwen38` or set KESTREL_MODEL_PACKAGE_PATH",
            library.display()
        );
        return None;
    }
    let staging = unique_dir("kestrel-model-qwen38-package");
    fs::write(staging.join("model.json"), MODEL_MANIFEST).expect("write manifest");
    fs::copy(&library, staging.join(LIBRARY_NAME)).expect("copy model package library");
    Some(PackageFixture {
        path: staging.clone(),
        cleanup: Some(staging),
    })
}

struct TempModelDir {
    path: PathBuf,
}

impl TempModelDir {
    fn qwen38() -> Self {
        let path = unique_dir("kestrel-model-qwen38-e2e");
        fs::write(path.join("tokenizer.json"), QWEN38_TOKENIZER).expect("write tokenizer");
        fs::write(path.join("config.json"), QWEN38_CONFIG).expect("write config");
        fs::write(
            path.join("generation_config.json"),
            r#"{
                "bos_token_id": 2,
                "do_sample": true,
                "eos_token_id": [2, 3],
                "pad_token_id": 2,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95
            }"#,
        )
        .expect("write generation config");
        fs::write(
            path.join("tokenizer_config.json"),
            r#"{
                "tokenizer_class": "Qwen2Tokenizer",
                "eos_token": "<|im_end|>",
                "added_tokens_decoder": {
                    "1": {"content": "<|im_start|>"},
                    "2": {"content": "<|im_end|>"},
                    "3": {"content": "<|endoftext|>"}
                }
            }"#,
        )
        .expect("write tokenizer config");
        fs::write(path.join("chat_template.jinja"), QWEN38_CHAT_TEMPLATE)
            .expect("write chat template");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn engine_config(
    model_dir: &Path,
    options: serde_json::Map<String, serde_json::Value>,
) -> ModelCreateConfig {
    ModelCreateConfig {
        model_dir: model_dir.to_path_buf(),
        backend_plugin_path: PathBuf::from("missing-backend-plugin"),
        device_index: 0,
        compute_dtype: None,
        max_context: 128,
        max_sequences: 2,
        block_size: 16,
        kv_blocks: Some(64),
        options,
    }
}

#[test]
fn qwen38_model_package_protocol_roundtrips_over_abi() {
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
    assert_eq!(
        metadata.capabilities,
        KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
            | KESTREL_MODEL_CAP_QSA
            | KESTREL_MODEL_CAP_TOKENIZER
            | KESTREL_MODEL_CAP_CHAT
            | KESTREL_MODEL_CAP_TOOLS
            | KESTREL_MODEL_CAP_REASONING
            | KESTREL_MODEL_CAP_VISION
    );
    assert_eq!(metadata.capabilities & KESTREL_MODEL_CAP_DRAFTER_DFLASH2, 0);

    let directory = TempModelDir::qwen38();
    let protocol = package
        .create_protocol(directory.path(), Some(&json!({})))
        .expect("create protocol");
    let info = protocol.info().expect("model info");
    assert_eq!(info.model_family, MODEL_FAMILY);
    assert_eq!(info.architecture, ARCHITECTURE);
    assert_eq!(info.vocab_size, 248_320);
    assert_eq!(info.context_length, 262_144);
    assert_eq!(info.defaults.temperature, Some(1.0));
    assert_eq!(info.defaults.top_p, Some(0.95));
    assert_eq!(info.defaults.top_k, Some(20));
    assert_eq!(info.stop_token_ids, vec![EOS_TOKEN_ID, ENDOFTEXT_ID]);
    assert!(info.stop_strings.is_empty());
    assert!(info.capabilities.iter().any(|item| item == "chat"));
    assert!(info.capabilities.iter().any(|item| item == "tools"));
    assert!(info.capabilities.iter().any(|item| item == "reasoning"));

    assert_eq!(
        protocol.tokenize("hello world", false).expect("tokenize"),
        vec![HELLO_ID, WORLD_ID]
    );
    assert_eq!(
        protocol
            .detokenize(&[HELLO_ID, WORLD_ID], true)
            .expect("detokenize"),
        "helloworld"
    );

    let open_request = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": true},
        "thinking_token_budget": 4
    });
    let open_rendered = protocol
        .chat_render(open_request.as_object().expect("request object"))
        .expect("chat render open");
    assert_eq!(
        open_rendered.tokens,
        protocol
            .tokenize(OPEN_PROMPT, false)
            .expect("tokenize expected open prompt")
    );
    assert!(open_rendered.open_thinking);
    assert_eq!(open_rendered.thinking_budget_max, Some(4));
    assert_eq!(open_rendered.thinking_close_token_id, Some(THINK_CLOSE_ID));
    assert_eq!(open_rendered.stop_token_ids, vec![EOS_TOKEN_ID]);
    assert!(open_rendered.stop_strings.is_empty());

    let closed_request = json!({
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let closed_rendered = protocol
        .chat_render(closed_request.as_object().expect("request object"))
        .expect("chat render closed");
    assert_eq!(
        closed_rendered.tokens,
        protocol
            .tokenize(CLOSED_PROMPT, false)
            .expect("tokenize expected closed prompt")
    );
    assert!(!closed_rendered.open_thinking);
    assert_eq!(closed_rendered.thinking_budget_max, None);
    assert_eq!(closed_rendered.stop_token_ids, vec![EOS_TOKEN_ID]);

    let options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: open_rendered.open_thinking,
        request: Some(open_request.as_object().expect("request object").clone()),
        stop_token_ids: vec![EOS_TOKEN_ID],
        stop_strings: Vec::new(),
    };
    let mut parser = protocol
        .create_output_parser(&options)
        .expect("create output parser");
    let parsed = parser
        .push(
            &[
                PLAN_ID,
                THINK_CLOSE_ID,
                DOUBLE_NEWLINE_ID,
                ANSWER_ID,
                EOS_TOKEN_ID,
            ],
            true,
        )
        .expect("parse output");
    assert!(!parsed.stopped);
    assert!(!parsed.has_tool_calls);
    assert_eq!(
        parsed.events,
        vec![
            OutputEvent::Reasoning {
                text: "plan".to_string()
            },
            OutputEvent::Content {
                text: "answer".to_string()
            },
        ]
    );
    drop(parser);

    let array_options = package
        .create_protocol(directory.path(), Some(&json!([])))
        .expect_err("protocol options must be an object");
    assert!(array_options.to_string().contains("protocol_create"));

    let mut bad_request = serde_json::Map::new();
    bad_request.insert("tools".to_string(), json!("bad"));
    let bad_parser_options = OutputParserOptions {
        mode: ParserMode::Chat,
        open_thinking: false,
        request: Some(bad_request),
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
    };
    let parser_error = protocol
        .create_output_parser(&bad_parser_options)
        .err()
        .expect("invalid tools must fail");
    assert!(
        parser_error.to_string().contains("tools must be an array"),
        "{parser_error}"
    );
}

#[test]
fn qwen38_engine_create_rejects_unsupported_options_fail_closed() {
    let Some(fixture) = package_fixture() else {
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Qwen3.8 model package");
    let directory = TempModelDir::qwen38();

    let mut unknown = serde_json::Map::new();
    unknown.insert("unknownEngineOption".to_string(), json!(true));
    let error = package
        .create_engine(&engine_config(directory.path(), unknown))
        .expect_err("unknown engine option must fail");
    assert!(
        matches!(error, BackendError::Status { code, .. } if code == KESTREL_ERR_INVALID_ARG),
        "unexpected error: {error}"
    );

    let mut dflash = serde_json::Map::new();
    dflash.insert("dflash2ModelDir".to_string(), json!("draft-dir"));
    let error = package
        .create_engine(&engine_config(directory.path(), dflash))
        .expect_err("Qwen3.8 package must reject DFlash2 options");
    assert!(
        matches!(error, BackendError::Status { code, .. } if code == KESTREL_ERR_INVALID_ARG),
        "unexpected error: {error}"
    );

    let mut dependent = serde_json::Map::new();
    dependent.insert("kvStoreDir".to_string(), json!("kv-dir"));
    let error = package
        .create_engine(&engine_config(directory.path(), dependent))
        .expect_err("dependent option without kvTierRamMb must fail");
    assert!(
        matches!(error, BackendError::Status { code, .. } if code == KESTREL_ERR_INVALID_ARG),
        "unexpected error: {error}"
    );
}
