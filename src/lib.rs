// SPDX-License-Identifier: Apache-2.0

//! Qwen3.8-Flash-Next model package.
//!
//! Qwen3.8 shares the Qwen4-Exp runtime, weight layout and protocol with the
//! Qwen4 model package. This crate ships a second Model Package ABI v1.0
//! cdylib with its own manifest, ABI entry points and plugin identity while
//! reusing the `kestrel-model-qwen4` rlib engine, model and protocol.

#![deny(unsafe_op_in_unsafe_fn)]

mod abi;
