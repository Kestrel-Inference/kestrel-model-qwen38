# kestrel-model-qwen38

本仓负责模型配置、协议和 ABI 适配，执行引擎复用固定标签的 Qwen4 库。跨仓修改同时验证独立构建和本地联调，避免重复导出插件符号。

仅对接 Kestrel v1.0 C ABI，版本和能力不符直接报错。禁止透传异常、panic 或语言运行时类型。通用策略放回核心。热路径不读环境变量，禁止 Python 和 libtorch。保护用户改动，权重、缓存和产物留在仓外。

Rust 文件最多 800 行，lint 抑制需附可审查理由。运行 `cargo fmt --check`、`cargo clippy --all-targets -- -D warnings`、`cargo test` 和 `cargo build`。设置 KESTREL_REF_PLUGIN_PATH 验证后端集成。
同级有 kestrel-core 时遵循其 AGENTS.md，从核心目录执行 `bash scripts/check.sh --all`。按实际运行报告测试、设备、跳过项和未验证能力。
