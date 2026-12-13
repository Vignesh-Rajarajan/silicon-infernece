//! `inkling-rs`: custom Rust inference engine for Thinking Machines' Inkling-2-Mini (`inkling2_loop`).
//!
//! Exposing a library crate (`lib.rs`) lets `src/main.rs`, `tests/`, `examples/`, and future
//! binaries (`loadgen`, `compare`) share the exact same GGUF loader, quantization kernels, and
//! model execution code without duplicating modules.

pub mod chat;
pub mod config;
pub mod engine;
pub mod gguf;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod mmap;
pub mod model;
pub mod ops;
pub mod quant;
pub mod sampler;
#[cfg(target_os = "macos")]
pub mod server;
pub mod tokenizer;
