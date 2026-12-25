// SPDX-License-Identifier: Apache-2.0

//! Model Package ABI v1.0 adapter for Qwen3.8-Flash-Next models.
//!
//! This cdylib wraps the shared Qwen4-Exp engine, model and protocol behind
//! the versioned model package C ABI with Qwen3.8 package identity. It
//! contains no backend/vendor logic. The repeated ABI boundary code lives in
//! `kestrel-model-package`; this file only supplies the Qwen3.8 package
//! identity, engine loader and protocol constructor.

mod options;

#[cfg(test)]
mod protocol;

use std::path::Path;

use kestrel_engine::EngineError;
use kestrel_model_abi::{
    KESTREL_MODEL_CAP_CHAT, KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS,
    KESTREL_MODEL_CAP_REASONING, KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS,
    KESTREL_MODEL_CAP_VISION, KestrelModelApi, KestrelModelPlugin, KestrelModelPluginInfo,
    KestrelStatus,
};
use kestrel_model_package::{EngineCreateParams, Package, PackageInfo};
use kestrel_model_protocol::{ModelProtocol, ProtocolError};

use kestrel_model_qwen4::engine::{Qwen4Engine, Qwen4EngineConfig};
use kestrel_model_qwen4::protocol::Qwen4Protocol;

use options::{BaseCreateConfig, parse_engine_config};

const PLUGIN_NAME: &[u8] = b"kestrel-model-qwen38";
const PACKAGE_VERSION: &[u8] = b"1.0.0";
const MODEL_FAMILY: &[u8] = b"qwen4_exp";
const MODEL_ARCHITECTURE: &[u8] = b"Qwen4ExpForConditionalGeneration";

const CAPABILITY_MASK: u64 = KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
    | KESTREL_MODEL_CAP_QSA
    | KESTREL_MODEL_CAP_TOKENIZER
    | KESTREL_MODEL_CAP_CHAT
    | KESTREL_MODEL_CAP_TOOLS
    | KESTREL_MODEL_CAP_REASONING
    | KESTREL_MODEL_CAP_VISION;

// Rust selects the inherent method when linked to a budget-aware Qwen4 release.
#[allow(
    dead_code,
    reason = "Only the pinned v1.0.0 runtime needs this compatibility check"
)]
trait LegacyBacking: Sized {
    fn load_stages_with_backing(
        backends: &[kestrel_engine::StageBackend],
        model_dir: &Path,
        config: Qwen4EngineConfig,
        ram: Option<u64>,
        ssd: Option<u64>,
        root: Option<std::path::PathBuf>,
    ) -> Result<Self, EngineError>;
}

impl LegacyBacking for Qwen4Engine {
    fn load_stages_with_backing(
        backends: &[kestrel_engine::StageBackend],
        model_dir: &Path,
        config: Qwen4EngineConfig,
        ram: Option<u64>,
        ssd: Option<u64>,
        root: Option<std::path::PathBuf>,
    ) -> Result<Self, EngineError> {
        if ram.is_some() || ssd.is_some() || root.is_some() {
            return Err(EngineError::Unsupported(
                "Qwen4 runtime lacks backing budget support".into(),
            ));
        }
        Self::load_stages(backends, model_dir, config)
    }
}

pub(super) struct Qwen38Package;

impl Package for Qwen38Package {
    const INFO: PackageInfo = PackageInfo {
        name: PLUGIN_NAME,
        package_version: PACKAGE_VERSION,
        model_family: MODEL_FAMILY,
        architecture: MODEL_ARCHITECTURE,
        capability_mask: CAPABILITY_MASK,
    };
    type Engine = Qwen4Engine;

    fn load_engine(params: EngineCreateParams<'_>) -> Result<Qwen4Engine, EngineError> {
        let (config, backing) = parse_engine_config(
            BaseCreateConfig {
                max_context: params.max_context,
                max_sequences: params.max_sequences,
                block_size: params.block_size,
                compute_dtype: params.compute_dtype,
                kv_blocks_override: params.kv_blocks_override,
            },
            params.options_json,
        )
        .map_err(EngineError::InvalidArgument)?;
        let backend = kestrel_engine::StageBackend {
            plugin_path: params.backend_plugin_path.to_path_buf(),
            device_index: params.device_index,
        };
        Qwen4Engine::load_stages_with_backing(
            &[backend],
            params.model_dir,
            config,
            backing.ram,
            backing.ssd,
            backing.root,
        )
    }

    fn create_protocol(model_dir: &Path) -> Result<Box<dyn ModelProtocol>, ProtocolError> {
        Ok(Box::new(Qwen4Protocol::new(model_dir)?))
    }
}

static MODEL_API: KestrelModelApi = kestrel_model_package::api::<Qwen38Package>();

/// # Safety
///
/// `out` must be null or point to a writable `KestrelModelPluginInfo` whose
/// first field (`struct_size`) is readable and whose size is at least
/// `KESTREL_MODEL_PLUGIN_INFO_SIZE` when non-zero.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_model_plugin_query_v1(
    want_major: u32,
    want_minor: u32,
    out: *mut KestrelModelPluginInfo,
) -> KestrelStatus {
    unsafe { kestrel_model_package::query_v1::<Qwen38Package>(want_major, want_minor, out) }
}

/// # Safety
///
/// `plugin_out` and `api_out` must be valid writable out-pointers. On success
/// the caller owns the returned plugin handle and must release it through
/// `KestrelModelApi::plugin_release`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kestrel_model_plugin_open_v1(
    abi_major: u32,
    abi_minor: u32,
    plugin_out: *mut *mut KestrelModelPlugin,
    api_out: *mut *const KestrelModelApi,
) -> KestrelStatus {
    unsafe { kestrel_model_package::open_v1(&MODEL_API, abi_major, abi_minor, plugin_out, api_out) }
}

#[cfg(test)]
mod tests {
    use std::mem::size_of;
    use std::ptr::null_mut;

    use kestrel_backend::ModelManifest;
    use kestrel_model_abi::{
        KESTREL_ERR_INVALID_ARG, KESTREL_ERR_UNSUPPORTED, KESTREL_MODEL_ABI_MAJOR,
        KESTREL_MODEL_ABI_MINOR, KESTREL_MODEL_API_SIZE, KESTREL_MODEL_CAP_CHAT,
        KESTREL_MODEL_CAP_QSA, KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS, KESTREL_MODEL_CAP_REASONING,
        KESTREL_MODEL_CAP_TOKENIZER, KESTREL_MODEL_CAP_TOOLS, KESTREL_MODEL_CAP_VISION, KESTREL_OK,
        KestrelModelApi, empty_model_plugin_info,
    };
    use serde_json::Value;

    use super::{
        CAPABILITY_MASK, MODEL_API, MODEL_ARCHITECTURE, MODEL_FAMILY, PACKAGE_VERSION, PLUGIN_NAME,
        kestrel_model_plugin_open_v1, kestrel_model_plugin_query_v1,
    };

    const MANIFEST_JSON: &str = include_str!("../../model.json");

    fn fixed_bytes(buffer: &[u8]) -> &[u8] {
        let len = buffer
            .iter()
            .position(|&byte| byte == 0)
            .unwrap_or(buffer.len());
        &buffer[..len]
    }

    #[test]
    fn query_reports_v1_0_qwen38_identity_and_capabilities() {
        let mut info = empty_model_plugin_info();
        let status = unsafe {
            kestrel_model_plugin_query_v1(
                KESTREL_MODEL_ABI_MAJOR,
                KESTREL_MODEL_ABI_MINOR,
                &mut info,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert_eq!(info.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(info.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert_eq!(fixed_bytes(&info.name), PLUGIN_NAME);
        assert_eq!(fixed_bytes(&info.package_version), PACKAGE_VERSION);
        assert_eq!(fixed_bytes(&info.model_family), MODEL_FAMILY);
        assert_eq!(fixed_bytes(&info.architecture), MODEL_ARCHITECTURE);
        assert_eq!(
            info.capability_mask,
            KESTREL_MODEL_CAP_QUANTIZED_WEIGHTS
                | KESTREL_MODEL_CAP_QSA
                | KESTREL_MODEL_CAP_TOKENIZER
                | KESTREL_MODEL_CAP_CHAT
                | KESTREL_MODEL_CAP_TOOLS
                | KESTREL_MODEL_CAP_REASONING
                | KESTREL_MODEL_CAP_VISION
        );
        assert_eq!(
            info.capability_mask & kestrel_model_abi::KESTREL_MODEL_CAP_DRAFTER_DFLASH2,
            0
        );
        assert_eq!(info.capability_mask, CAPABILITY_MASK);
        assert_eq!(
            info.struct_size,
            size_of::<kestrel_model_abi::KestrelModelPluginInfo>() as u32
        );
    }

    #[test]
    fn query_and_open_validate_abi_version_and_arguments() {
        let mut info = empty_model_plugin_info();
        assert_eq!(
            unsafe { kestrel_model_plugin_query_v1(2, KESTREL_MODEL_ABI_MINOR, &mut info) },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR + 1,
                    &mut info,
                )
            },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR,
                    null_mut(),
                )
            },
            KESTREL_ERR_INVALID_ARG
        );
        info.struct_size = 32;
        assert_eq!(
            unsafe {
                kestrel_model_plugin_query_v1(
                    KESTREL_MODEL_ABI_MAJOR,
                    KESTREL_MODEL_ABI_MINOR,
                    &mut info,
                )
            },
            KESTREL_ERR_INVALID_ARG
        );

        let mut plugin: *mut _ = null_mut();
        let mut api: *const KestrelModelApi = null_mut();
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR, null_mut(), &mut api)
            },
            KESTREL_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR, &mut plugin, null_mut())
            },
            KESTREL_ERR_INVALID_ARG
        );
        assert_eq!(
            unsafe { kestrel_model_plugin_open_v1(2, 0, &mut plugin, &mut api) },
            KESTREL_ERR_UNSUPPORTED
        );
        assert_eq!(
            unsafe {
                kestrel_model_plugin_open_v1(1, KESTREL_MODEL_ABI_MINOR + 1, &mut plugin, &mut api)
            },
            KESTREL_ERR_UNSUPPORTED
        );
        let release = MODEL_API.plugin_release.expect("release entry");
        assert_eq!(unsafe { release(null_mut()) }, KESTREL_ERR_INVALID_ARG);
    }

    #[test]
    fn open_returns_complete_v1_0_vtable_with_all_protocol_entries() {
        assert_eq!(
            size_of::<KestrelModelApi>(),
            KESTREL_MODEL_API_SIZE as usize
        );
        assert_eq!(size_of::<KestrelModelApi>(), 128);
        assert_eq!(MODEL_API.struct_size, KESTREL_MODEL_API_SIZE);
        assert_eq!(MODEL_API.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(MODEL_API.abi_minor, KESTREL_MODEL_ABI_MINOR);
        let mut plugin: *mut _ = null_mut();
        let mut api: *const KestrelModelApi = null_mut();
        let status = unsafe {
            kestrel_model_plugin_open_v1(
                KESTREL_MODEL_ABI_MAJOR,
                KESTREL_MODEL_ABI_MINOR,
                &mut plugin,
                &mut api,
            )
        };
        assert_eq!(status, KESTREL_OK);
        assert!(!plugin.is_null());
        assert!(!api.is_null());
        let table = unsafe { &*api };
        assert_eq!(table.struct_size, KESTREL_MODEL_API_SIZE);
        assert_eq!(table.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert!(table.plugin_release.is_some());
        assert!(table.engine_create.is_some());
        assert!(table.engine_destroy.is_some());
        assert!(table.engine_generate.is_some());
        assert!(table.engine_stats.is_some());
        assert!(table.protocol_create.is_some());
        assert!(table.protocol_destroy.is_some());
        assert!(table.protocol_model_info.is_some());
        assert!(table.protocol_tokenize.is_some());
        assert!(table.protocol_detokenize.is_some());
        assert!(table.protocol_chat_render.is_some());
        assert!(table.protocol_output_parser_create.is_some());
        assert!(table.output_parser_destroy.is_some());
        assert!(table.output_parser_push.is_some());
        let release = table.plugin_release.expect("release entry");
        assert_eq!(unsafe { release(plugin) }, KESTREL_OK);
    }

    #[test]
    fn manifest_matches_plugin_identity_and_capabilities() {
        let manifest =
            ModelManifest::from_json_bytes(MANIFEST_JSON.as_bytes()).expect("valid model manifest");
        assert_eq!(manifest.name, std::str::from_utf8(PLUGIN_NAME).unwrap());
        assert_eq!(
            manifest.package_version,
            std::str::from_utf8(PACKAGE_VERSION).unwrap()
        );
        assert_eq!(manifest.abi_major, KESTREL_MODEL_ABI_MAJOR);
        assert_eq!(manifest.abi_minor, KESTREL_MODEL_ABI_MINOR);
        assert_eq!(
            manifest.model_family,
            std::str::from_utf8(MODEL_FAMILY).unwrap()
        );
        assert_eq!(
            manifest.architecture,
            std::str::from_utf8(MODEL_ARCHITECTURE).unwrap()
        );
        assert_eq!(
            manifest.capabilities,
            vec![
                "quantized_weights",
                "qsa",
                "tokenizer",
                "chat",
                "tools",
                "reasoning",
                "vision",
            ]
        );
        assert!(manifest.runtime_dependencies.is_empty());
        assert_eq!(
            manifest.library.windows_x64.as_deref(),
            Some("kestrel_model_qwen38.dll")
        );
        assert_eq!(
            manifest.library.linux_x64.as_deref(),
            Some("libkestrel_model_qwen38.so")
        );
        assert_eq!(
            manifest.library.linux_arm64.as_deref(),
            Some("libkestrel_model_qwen38.so")
        );
        assert_eq!(
            manifest.library.macos_arm64.as_deref(),
            Some("libkestrel_model_qwen38.dylib")
        );
        let value: Value = serde_json::from_str(MANIFEST_JSON).expect("manifest JSON");
        assert_eq!(value["abiMajor"], 1);
        assert_eq!(value["abiMinor"], 0);
    }
}
