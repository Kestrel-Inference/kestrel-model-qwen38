// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::Path;

use kestrel_model_qwen4::qwen4::Qwen4TextConfig;

pub fn expected_capabilities(dir: &Path) -> Vec<&'static str> {
    let index_text = fs::read_to_string(dir.join("model.safetensors.index.json")).ok();
    let has_vision = index_text
        .as_deref()
        .is_some_and(|text| text.contains("model.visual.patch_embed.proj.weight"));
    let mut caps = vec!["tokenizer", "chat", "tools", "reasoning", "streaming"];
    if has_vision {
        caps.push("vision");
    }
    caps
}

pub fn assert_official_vision_config(config: &Qwen4TextConfig) {
    assert_eq!(config.rotary_dim, 64);
    assert_eq!(config.mrope_section, [11, 11, 10]);
    assert!(config.mrope_interleaved);
    assert_eq!(config.vision_start_token_id, 248_053);
    assert_eq!(config.vision_end_token_id, 248_054);
    assert_eq!(config.image_token_id, 248_056);
    assert_eq!(config.video_token_id, 248_057);
    let vision = config
        .vision
        .as_ref()
        .expect("official vision_config parsed");
    assert_eq!(vision.depth, 27);
    assert_eq!(vision.hidden_size, 1_152);
    assert_eq!(vision.intermediate_size, 4_304);
    assert_eq!(vision.num_heads, 16);
    assert_eq!(vision.head_dim, 72);
    assert_eq!(vision.patch_size, 16);
    assert_eq!(vision.temporal_patch_size, 2);
    assert_eq!(vision.merge_size, 2);
    assert_eq!(vision.num_position_embeddings, 2_304);
    assert_eq!(vision.position_side, 48);
    assert_eq!(vision.out_hidden_size, 2_560);
    assert_eq!(vision.in_channels, 3);
    assert_eq!(vision.min_pixels, 64 * 32 * 32);
    assert_eq!(vision.max_pixels, 1280 * 32 * 32);
    assert!(vision.gelu_tanh);
    assert!(vision.merge_grouped_patches);
    assert!(vision.dst_channel_first_patches);
}
