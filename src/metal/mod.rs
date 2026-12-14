//! Apple Silicon Metal GPU decode backend for Inkling-2-Mini.
//!
//! Architecture:
//! - `device`: `MTLDevice`, `MTLCommandQueue`, precompiled `.metallib` (with runtime source
//!   fallback), and cached `MTLComputePipelineState`s for every GGML format & op.
//! - `buffers`: Zero-copy `mmap` weight binding (`newBufferWithBytesNoCopy`, 16 KB aligned),
//!   constant-buffer `IqGrids`, packed F32 weight arena, scratch activations, and per-visit
//!   ring/global KV + short-conv state buffers.
//! - `graph`: Encodes the entire 48-visit looped forward pass into a single `MTLCommandBuffer`
//!   (with zero CPU readback during MoE routing) and reports per-token GPU timing & bandwidth.

pub mod buffers;
pub mod device;
pub mod graph;

pub use buffers::MetalState;
pub use device::MetalDevice;
pub use graph::MetalModel;

/// Peak unified memory bandwidth of the target Apple M2 MacBook Air (100 GB/s).
pub const M2_PEAK_BW_GBS: f64 = 100.0;

/// Per-token execution metrics collected by `MetalModel::forward_token`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetalTokenStats {
    /// End-to-end host wall time (commit -> waitUntilCompleted + logits copy), in milliseconds.
    pub wall_ms: f64,
    /// Pure GPU execution time (`GPUEndTime - GPUStartTime`), in milliseconds.
    pub gpu_ms: f64,
    /// Estimated total weight + KV bytes read from unified memory during this token step.
    pub bytes_read: u64,
}

impl MetalTokenStats {
    /// Effective memory bandwidth based on wall time (GB/s).
    pub fn wall_gb_s(&self) -> f64 {
        if self.wall_ms <= 0.0 {
            return 0.0;
        }
        (self.bytes_read as f64) / (self.wall_ms * 1e6)
    }

    /// Effective memory bandwidth based on pure GPU time (GB/s).
    pub fn gpu_gb_s(&self) -> f64 {
        if self.gpu_ms <= 0.0 {
            return 0.0;
        }
        (self.bytes_read as f64) / (self.gpu_ms * 1e6)
    }

    /// Percentage of M2 Air's default 100 GB/s peak bandwidth achieved (using GPU time if available).
    pub fn pct_peak(&self) -> f64 {
        self.pct_peak_of(M2_PEAK_BW_GBS)
    }

    /// Percentage of a configured peak memory bandwidth (`peak_bw_gbs`) achieved.
    pub fn pct_peak_of(&self, peak_bw_gbs: f64) -> f64 {
        if peak_bw_gbs <= 0.0 {
            return 0.0;
        }
        let bw = if self.gpu_ms > 0.0 {
            self.gpu_gb_s()
        } else {
            self.wall_gb_s()
        };
        (bw / peak_bw_gbs) * 100.0
    }
}

/// Computes `(p50, p95)` percentiles of a non-empty slice of `f64`.
pub fn percentiles(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let idx = |q: f64| -> usize {
        let pos = ((sorted.len() - 1) as f64 * q).round() as usize;
        pos.min(sorted.len() - 1)
    };
    (sorted[idx(0.50)], sorted[idx(0.95)])
}
