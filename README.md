# kestrel-model-qwen38

Qwen3.8-Flash-Next model package for **Kestrel Inference Runtime** (Model Package ABI v1.0).

Qwen3.8-Flash-Next package reusing the pinned `kestrel-model-qwen4` runtime crate with its own manifest/identity and Model ABI v1.0 entry points.

## Build & test

```bash
cargo build --release
KESTREL_REF_PLUGIN_PATH=/path/to/kestrel_backend_cpu_or_nvidia_plugin cargo test
```

Dependencies: `kestrel-core` v1.0.0 and `kestrel-model-qwen4` v1.0.0 (git tags).

The cdylib is `target/release/kestrel_model_qwen38.{dll,so,dylib}` with
`model.json` (`name=kestrel-model-qwen38`, `packageVersion=1.0.0`, `abiMajor=1`, `abiMinor=0`).
Dependencies are pinned to `kestrel-core` tag `v1.0.0`.
