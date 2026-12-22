// SPDX-License-Identifier: Apache-2.0

//! Parses `KestrelModelCreateArgs::options_json` into a [`Qwen4EngineConfig`]
//! for Qwen3.8-Flash-Next packages.
//!
//! All keys are camelCase JSON option names; unknown keys, malformed values,
//! and dependent-option violations are reported as invalid arguments. Qwen3.8
//! does not advertise or use a DFlash2 sidecar, so DFlash2-specific option
//! keys are not accepted.

use std::path::PathBuf;

use kestrel_kv::{HybridCheckpointLevel, RadixEvictionPolicy};
use kestrel_model_qwen4::engine::{Qwen4EngineConfig, Qwen4RuntimeOptions};
use kestrel_model_qwen4::qwen4::{
    Qwen4KvQuant, Qwen4KvTierConfig, Qwen4LoadOptions, Qwen4OffloadConfig, Qwen4WeightQuant,
};
use serde_json::{Map, Value};

pub(super) const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;
pub(super) const DEFAULT_PREFIX_STATE_SLOTS: usize = 4;
pub(super) const DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

pub(super) struct BaseCreateConfig {
    pub(super) max_context: usize,
    pub(super) max_sequences: usize,
    pub(super) block_size: usize,
    pub(super) compute_dtype: Option<u32>,
    pub(super) kv_blocks_override: Option<usize>,
}

#[derive(Debug, Default, PartialEq)]
pub(super) struct Backing {
    pub ram: Option<u64>,
    pub ssd: Option<u64>,
    pub root: Option<PathBuf>,
}

pub(super) fn parse_engine_config(
    base: BaseCreateConfig,
    options_json: &[u8],
) -> Result<(Qwen4EngineConfig, Backing), String> {
    let mut backing = Backing::default();
    let options = parse_options_object(options_json)?;
    let mut prefill_chunk_tokens: Option<usize> = None;
    let mut prefix_state_slots: Option<usize> = None;
    let mut radix_eviction_policy: Option<RadixEvictionPolicy> = None;
    let mut hybrid_checkpoints_level: Option<HybridCheckpointLevel> = None;
    let mut vram_reserve_bytes: Option<u64> = None;
    let mut dense_quant: Option<Qwen4WeightQuant> = None;
    let mut expert_quant: Option<Qwen4WeightQuant> = None;
    let mut expert_vram_mb: Option<u64> = None;
    let mut expert_store_dir: Option<PathBuf> = None;
    let mut kv_tier_ram_mb: Option<u64> = None;
    let mut kv_store_dir: Option<PathBuf> = None;
    let mut kv_quant: Option<Qwen4KvQuant> = None;

    for (key, value) in &options {
        match key.as_str() {
            "tierRamMb" => backing.ram = Some(mib_to_bytes(key, u64_option(key, value)?)?),
            "tierSsdMb" => backing.ssd = Some(mib_to_bytes(key, u64_option(key, value)?)?),
            "tierStoreDir" => backing.root = Some(path_option(key, value)?),
            "prefillChunkTokens" => {
                prefill_chunk_tokens = Some(usize_option(key, value)?);
            }
            "prefixStateSlots" => {
                prefix_state_slots = Some(usize_option(key, value)?);
            }
            "radixEvictionPolicy" => {
                let text = string_option(key, value)?;
                radix_eviction_policy = Some(
                    RadixEvictionPolicy::parse_str(&text)
                        .map_err(|error| format!("{key}: {error}"))?,
                );
            }
            "hybridCheckpointsLevel" => {
                let text = string_option(key, value)?;
                hybrid_checkpoints_level = Some(
                    HybridCheckpointLevel::parse_str(&text)
                        .map_err(|error| format!("{key}: {error}"))?,
                );
            }
            "vramReserveBytes" => {
                vram_reserve_bytes = Some(u64_option(key, value)?);
            }
            "denseQuant" => {
                dense_quant = Some(quant_option(key, value)?);
            }
            "expertQuant" => {
                expert_quant = Some(quant_option(key, value)?);
            }
            "expertVramMb" => {
                expert_vram_mb = Some(u64_option(key, value)?);
            }
            "expertStoreDir" => {
                expert_store_dir = Some(path_option(key, value)?);
            }
            "kvTierRamMb" => {
                kv_tier_ram_mb = Some(u64_option(key, value)?);
            }
            "kvStoreDir" => {
                kv_store_dir = Some(path_option(key, value)?);
            }
            "kvQuant" => {
                let text = string_option(key, value)?;
                let parsed =
                    Qwen4KvQuant::parse_str(&text).map_err(|error| format!("{key}: {error}"))?;
                kv_quant = Some(parsed);
            }
            other => {
                return Err(format!("unknown engine option `{other}`"));
            }
        }
    }

    let tier_configs = resolve_tiers(
        expert_vram_mb,
        expert_store_dir,
        kv_tier_ram_mb,
        kv_store_dir,
        kv_quant,
    )?;

    let load_options = if dense_quant.is_some() || expert_quant.is_some() {
        Some(Qwen4LoadOptions {
            dense: dense_quant.unwrap_or_default(),
            experts: expert_quant.unwrap_or_default(),
            ..Default::default()
        })
    } else {
        None
    };

    Ok((
        Qwen4EngineConfig {
            max_context: base.max_context,
            max_sequences: base.max_sequences,
            block_size: base.block_size,
            compute_dtype: base.compute_dtype,
            kv_blocks_override: base.kv_blocks_override,
            dflash2_model_dir: None,
            prefill_chunk_tokens: prefill_chunk_tokens.unwrap_or(DEFAULT_PREFILL_CHUNK_TOKENS),
            prefix_state_slots: prefix_state_slots.unwrap_or(DEFAULT_PREFIX_STATE_SLOTS),
            radix_eviction_policy: radix_eviction_policy.unwrap_or_default(),
            hybrid_checkpoints_level: hybrid_checkpoints_level.unwrap_or_default(),
            post_load_vram_reserve_bytes: vram_reserve_bytes
                .unwrap_or(DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES),
            runtime: Qwen4RuntimeOptions {
                load_options,
                tier_configs,
                dflash2_load_options: None,
                ..Default::default()
            },
        },
        backing,
    ))
}

type Tiers = (Option<Qwen4OffloadConfig>, Option<Qwen4KvTierConfig>);

fn resolve_tiers(
    expert_vram_mb: Option<u64>,
    expert_store_dir: Option<PathBuf>,
    kv_tier_ram_mb: Option<u64>,
    kv_store_dir: Option<PathBuf>,
    kv_quant: Option<Qwen4KvQuant>,
) -> Result<Option<Tiers>, String> {
    if expert_store_dir.is_some() && expert_vram_mb.is_none() {
        return Err("expertStoreDir requires expertVramMb".to_string());
    }
    if kv_store_dir.is_some() && kv_tier_ram_mb.is_none() {
        return Err("kvStoreDir requires kvTierRamMb".to_string());
    }

    let offload = match expert_vram_mb {
        Some(mb) => Some(Qwen4OffloadConfig {
            vram_cache_bytes: mib_to_bytes("expertVramMb", mb)?,
            store_dir: expert_store_dir,
        }),
        None => None,
    };
    let kv_tier = match kv_tier_ram_mb {
        Some(mb) => Some(Qwen4KvTierConfig {
            ram_cache_bytes: mib_to_bytes("kvTierRamMb", mb)?,
            store_dir: kv_store_dir,
            quant: kv_quant.unwrap_or_default(),
        }),
        None => None,
    };
    let tier_configs = if expert_vram_mb.is_some() || kv_tier_ram_mb.is_some() {
        Some((offload, kv_tier))
    } else {
        None
    };
    Ok(tier_configs)
}

fn parse_options_object(options_json: &[u8]) -> Result<Map<String, Value>, String> {
    if options_json.is_empty() {
        return Ok(Map::new());
    }
    let text = std::str::from_utf8(options_json)
        .map_err(|error| format!("options_json is not valid UTF-8: {error}"))?;
    let value: Value = serde_json::from_str(text)
        .map_err(|error| format!("options_json is not valid JSON: {error}"))?;
    match value {
        Value::Object(map) => Ok(map),
        _ => Err("options_json must be a JSON object".to_string()),
    }
}

fn u64_option(key: &str, value: &Value) -> Result<u64, String> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .ok_or_else(|| format!("{key} must be a non-negative integer")),
        Value::String(text) => text
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("{key} must be a non-negative integer, got '{text}'")),
        _ => Err(format!("{key} must be a non-negative integer")),
    }
}

fn usize_option(key: &str, value: &Value) -> Result<usize, String> {
    let raw = u64_option(key, value)?;
    let max = u64::try_from(usize::MAX).unwrap_or(u64::MAX);
    if raw > max {
        return Err(format!("{key} value {raw} does not fit in usize"));
    }
    usize::try_from(raw).map_err(|_| format!("{key} value {raw} does not fit in usize"))
}

fn string_option(key: &str, value: &Value) -> Result<String, String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        _ => Err(format!("{key} must be a string")),
    }
}

fn path_option(key: &str, value: &Value) -> Result<PathBuf, String> {
    let text = string_option(key, value)?;
    if text.trim().is_empty() {
        return Err(format!("{key} must not be empty"));
    }
    Ok(PathBuf::from(text))
}

fn quant_option(key: &str, value: &Value) -> Result<Qwen4WeightQuant, String> {
    let text = string_option(key, value)?;
    Qwen4WeightQuant::parse(&text).map_err(|message| format!("{key}: {message}"))
}

fn mib_to_bytes(key: &str, mb: u64) -> Result<u64, String> {
    mb.checked_mul(MIB)
        .ok_or_else(|| format!("{key} value {mb} MiB overflows u64 bytes"))
}

#[cfg(test)]
mod tests {
    use kestrel_kv::{HybridCheckpointLevel, RadixEvictionPolicy};
    use kestrel_model_qwen4::engine::Qwen4EngineConfig;
    use kestrel_model_qwen4::qwen4::{Qwen4KvQuant, Qwen4OffloadConfig, Qwen4WeightQuant};

    use super::{
        BaseCreateConfig, DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES, DEFAULT_PREFILL_CHUNK_TOKENS,
        DEFAULT_PREFIX_STATE_SLOTS, parse_engine_config,
    };

    fn base() -> BaseCreateConfig {
        BaseCreateConfig {
            max_context: 128,
            max_sequences: 2,
            block_size: 16,
            compute_dtype: None,
            kv_blocks_override: Some(64),
        }
    }

    fn parse(json: &str) -> Result<Qwen4EngineConfig, String> {
        parse_engine_config(base(), json.as_bytes()).map(|pair| pair.0)
    }

    #[test]
    fn backing_options_preserve_zero_and_bytes() {
        let (_, budget) = parse_engine_config(
            base(),
            br#"{"tierRamMb":"0","tierSsdMb":68,"tierStoreDir":"cache"}"#,
        )
        .unwrap();
        assert_eq!(budget.ram, Some(0));
        assert_eq!(budget.ssd, Some(68 << 20));
        assert_eq!(budget.root.as_deref(), Some(std::path::Path::new("cache")));
        assert!(parse(r#"{"tierRamMb":18446744073709551615}"#).is_err());
    }

    #[test]
    fn empty_options_apply_adapter_defaults() {
        let config = parse("{}").expect("empty options");
        assert_eq!(config.max_context, 128);
        assert_eq!(config.max_sequences, 2);
        assert_eq!(config.block_size, 16);
        assert_eq!(config.compute_dtype, None);
        assert_eq!(config.kv_blocks_override, Some(64));
        assert_eq!(config.prefill_chunk_tokens, DEFAULT_PREFILL_CHUNK_TOKENS);
        assert_eq!(config.prefix_state_slots, DEFAULT_PREFIX_STATE_SLOTS);
        assert_eq!(
            config.post_load_vram_reserve_bytes,
            DEFAULT_POST_LOAD_VRAM_RESERVE_BYTES
        );
        assert_eq!(config.radix_eviction_policy, RadixEvictionPolicy::StateCost);
        assert_eq!(
            config.hybrid_checkpoints_level,
            HybridCheckpointLevel::ForkEndpoint
        );
        assert!(config.dflash2_model_dir.is_none());
        assert!(config.runtime.load_options.is_none());
        assert!(config.runtime.tier_configs.is_none());
        assert!(config.runtime.dflash2_load_options.is_none());

        let empty = parse_engine_config(base(), b"")
            .expect("empty bytes options")
            .0;
        assert_eq!(empty, config);
    }

    #[test]
    fn options_override_every_supported_field() {
        let json = r#"{
            "prefillChunkTokens": "256",
            "prefixStateSlots": 8,
            "radixEvictionPolicy": "lru",
            "hybridCheckpointsLevel": "chunked",
            "vramReserveBytes": "1048576",
            "denseQuant": "w8",
            "expertQuant": "W4",
            "expertVramMb": 512,
            "expertStoreDir": "experts-dir",
            "kvTierRamMb": "64",
            "kvStoreDir": "kv-dir",
            "kvQuant": "fp8"
        }"#;
        let config = parse(json).expect("valid options");
        assert_eq!(config.prefill_chunk_tokens, 256);
        assert_eq!(config.prefix_state_slots, 8);
        assert_eq!(config.radix_eviction_policy, RadixEvictionPolicy::Lru);
        assert_eq!(
            config.hybrid_checkpoints_level,
            HybridCheckpointLevel::Chunked
        );
        assert_eq!(config.post_load_vram_reserve_bytes, 1_048_576);
        assert!(config.dflash2_model_dir.is_none());
        let runtime = &config.runtime;
        let load = runtime.load_options.expect("load options");
        assert_eq!(load.dense, Qwen4WeightQuant::W8PerChannel);
        assert_eq!(load.experts, Qwen4WeightQuant::W4Group32);
        assert!(runtime.dflash2_load_options.is_none());
        let (offload, kv_tier) = runtime.tier_configs.clone().expect("tier configs");
        assert_eq!(
            offload,
            Some(Qwen4OffloadConfig {
                vram_cache_bytes: 512 * 1024 * 1024,
                store_dir: Some(std::path::PathBuf::from("experts-dir")),
            })
        );
        let kv_tier = kv_tier.expect("kv tier config");
        assert_eq!(kv_tier.ram_cache_bytes, 64 * 1024 * 1024);
        assert_eq!(kv_tier.store_dir, Some(std::path::PathBuf::from("kv-dir")));
        assert_eq!(kv_tier.quant, Qwen4KvQuant::Fp8);
    }

    #[test]
    fn qwen38_never_enables_a_dflash2_draft() {
        let config = parse("{}").expect("options without draft");
        assert!(config.dflash2_model_dir.is_none());
        assert!(config.runtime.dflash2_load_options.is_none());
    }

    #[test]
    fn kv_quant_without_tier_ram_is_ignored_like_env_defaults() {
        let config = parse(r#"{"kvQuant": "w4"}"#).expect("kvQuant alone is inert");
        assert!(config.runtime.tier_configs.is_none());
    }

    #[test]
    fn invalid_options_are_rejected() {
        for (json, needle) in [
            (r#"{"unknownKey": 1}"#, "unknown engine option"),
            ("not json", "not valid JSON"),
            (r#"[]"#, "JSON object"),
            (r#"{"prefillChunkTokens": -1}"#, "prefillChunkTokens"),
            (r#"{"denseQuant": "fp8"}"#, "denseQuant"),
            (r#"{"expertQuant": 4}"#, "expertQuant"),
            (r#"{"radixEvictionPolicy": "fifo"}"#, "radixEvictionPolicy"),
            (
                r#"{"hybridCheckpointsLevel": "wrong"}"#,
                "hybridCheckpointsLevel",
            ),
            (
                r#"{"kvStoreDir": "dir"}"#,
                "kvStoreDir requires kvTierRamMb",
            ),
            (
                r#"{"expertStoreDir": "dir"}"#,
                "expertStoreDir requires expertVramMb",
            ),
            (
                r#"{"dflash2ModelDir": "dir"}"#,
                "unknown engine option `dflash2ModelDir`",
            ),
            (
                r#"{"disableDflash2": true}"#,
                "unknown engine option `disableDflash2`",
            ),
            (
                r#"{"dflash2DenseQuant": "none"}"#,
                "unknown engine option `dflash2DenseQuant`",
            ),
            (r#"{"kvStoreDir": ""}"#, "must not be empty"),
            (
                r#"{"expertVramMb": 18446744073709551615}"#,
                "overflows u64 bytes",
            ),
        ] {
            let error = parse(json).expect_err("invalid options must fail");
            assert!(error.contains(needle), "{json}: {error}");
        }
    }
}
