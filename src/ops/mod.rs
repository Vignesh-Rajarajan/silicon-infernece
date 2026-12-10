//! Core CPU math primitives for Inkling-2-Mini (M4 reference implementation).
//!
//! Written in plain `f32` for clarity and numerical verification against `llama.cpp`.
//! In M6 (NEON + Rayon) and M7 (Metal), these exact function boundaries become our
//! optimization targets without changing `src/model/inkling.rs`.

pub mod attention;
pub mod conv;
pub mod moe;
pub mod norm;
