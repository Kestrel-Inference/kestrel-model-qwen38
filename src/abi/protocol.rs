// SPDX-License-Identifier: Apache-2.0

//! Test-only protocol callbacks bound to the Qwen3.8 model package.
//!
//! Production builds use the same shared callbacks through
//! `kestrel_model_package::api::<Qwen38Package>()`. Keeping thin bindings here
//! lets the ABI protocol tests keep calling the extern "C" entry points.

use kestrel_model_abi::{
    KestrelModelPlugin, KestrelModelProtocol, KestrelModelProtocolCreateArgs, KestrelStatus,
};

pub(super) use kestrel_model_package::{
    output_parser_destroy, output_parser_push, protocol_chat_render, protocol_destroy,
    protocol_detokenize, protocol_model_info, protocol_output_parser_create, protocol_tokenize,
};

pub(super) unsafe extern "C" fn protocol_create(
    plugin: *mut KestrelModelPlugin,
    args: *const KestrelModelProtocolCreateArgs,
    protocol_out: *mut *mut KestrelModelProtocol,
) -> KestrelStatus {
    unsafe {
        kestrel_model_package::protocol_create::<super::Qwen38Package>(plugin, args, protocol_out)
    }
}

#[cfg(test)]
mod tests;
