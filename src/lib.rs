//! `silicon-infer`: custom Rust + Apple Metal GGUF inference engine for Apple Silicon.
//!
//! Currently implements the `inkling2_loop` architecture (Inkling-2-Mini) alongside reusable
//! GGUF loading, zero-copy Metal weight binding, 15 GGML quantization/GEMM kernels, sampling,
//! and an OpenAI-compatible HTTP server.

pub mod chat;
pub mod config;
pub mod decision;
pub mod engine;
pub mod generation;
pub mod gguf;
pub mod json_grammar;
pub mod litertlm;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod mmap;
pub mod mode;
pub mod model;
pub mod ops;
pub mod quant;
pub mod repl;
pub mod sampler;
#[cfg(target_os = "macos")]
pub mod server;
pub mod speculative;
pub mod stream;
pub mod tokenizer;
pub mod tool_call;
