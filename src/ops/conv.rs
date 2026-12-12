//! Causal 4-tap depthwise short convolutions (`sconv`) for Inkling-2-Mini.
//!
//! Why Inkling-2 puts short convolutions in four places per layer:
//! 1. `k_sconv` & `v_sconv` (width 1024 = 8 KV heads * 128): injects local 4-token context into
//!    Keys and Values so NoPE attention can track local phrase order without RoPE.
//! 2. `attn_post_conv` & `ffn_post_conv` (width 2304): smooths residual updates before adding
//!    them to the depth residual bank.
//!
//! On the 4 global layers (5, 11, 17, 23), `k_sconv` and `v_sconv` also add a *dynamic*
//! per-head kernel projected from the input (`weight_proj: 2304 -> 32 = 8 KV heads * 4 taps`).

/// Fixed-size causal convolution state holding the last `K - 1` (3) input vectors for one stream.
#[derive(Clone)]
pub struct ShortConvState {
    pub channels: usize,
    pub kernel_size: usize,
    /// Ring/shift buffer of length `(kernel_size - 1) * channels`.
    /// Slot `0` is oldest (`t - 3`), slot `kernel_size - 2` is most recent (`t - 1`).
    pub history: Vec<f32>,
}

impl ShortConvState {
    pub fn new(channels: usize, kernel_size: usize) -> Self {
        Self {
            channels,
            kernel_size,
            history: vec![0.0; (kernel_size - 1) * channels],
        }
    }

    pub fn reset(&mut self) {
        self.history.fill(0.0);
    }

    /// Runs one causal step of a **static** depthwise 1D convolution with residual + scaling:
    ///   `conv[c] = sum_{t=0..K-2} w[c, t] * hist[t, c] + w[c, K-1] * x[c]`
    ///   `out[c]  = (x[c] + conv[c]) / sqrt(K + 1)`  (for K=4, divides by sqrt(5))
    ///
    /// Weight layout in GGUF (`SSM_CONV`): `(kernel_size=4, channels)` -> for channel `c`, the 4
    /// taps are contiguous at `weight[c * 4 .. c * 4 + 4]` where index 0 is oldest (`t - 3`) and
    /// index 3 is current (`t`).
    pub fn step_static(&mut self, x: &[f32], weight: &[f32], out: &mut [f32]) {
        let c_dim = self.channels;
        let k = self.kernel_size;
        let hist_slots = k - 1;
        let inv_scale = 1.0 / ((k + 1) as f32).sqrt();
        debug_assert_eq!(x.len(), c_dim);
        debug_assert_eq!(out.len(), c_dim);
        debug_assert_eq!(weight.len(), k * c_dim);

        for c in 0..c_dim {
            let w = &weight[c * k..(c + 1) * k];
            let mut acc = 0.0f32;
            for t in 0..hist_slots {
                acc += w[t] * self.history[t * c_dim + c];
            }
            acc += w[hist_slots] * x[c];
            out[c] = (x[c] + acc) * inv_scale;
        }

        // Shift history left by 1 token and store current input `x` as the newest slot.
        if hist_slots > 1 {
            self.history.copy_within(c_dim.., 0);
        }
        let last_off = (hist_slots - 1) * c_dim;
        self.history[last_off..last_off + c_dim].copy_from_slice(x);
    }

    /// Runs one causal step of a **dynamic** per-head convolution (used by `k_sconv` and `v_sconv`
    /// on global layers 5, 11, 17, 23).
    ///
    /// - `static_w`: `(4, 1024)` per-channel static taps (`0` = oldest `t-3`, `3` = current `t`).
    /// - `dyn_w`: `(4, n_kv_heads)` = `(4, 8)` input-dependent taps laid out as `[h * k + lag]`
    ///   where `lag = 0` is current token (`t`), `lag = 1` is `t - 1`, ..., `lag = 3` is `t - 3`.
    /// - Output is `(x + static_conv + dyn_conv) / sqrt(2 * k + 1)` (= `/ 3.0` for `k = 4`).
    pub fn step_dynamic(
        &mut self,
        x: &[f32],
        static_w: &[f32],
        dyn_w: &[f32],
        n_kv_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let c_dim = self.channels;
        let k = self.kernel_size;
        let hist_slots = k - 1;
        let inv_scale = 1.0 / ((2 * k + 1) as f32).sqrt();

        for h in 0..n_kv_heads {
            // Dynamic weights are laid out as `{k, n_kv_heads}`: for head `h`, `[h * k + lag]`
            // where `lag = 0` is current token (`t`) and `lag = 3` is oldest (`t - 3`).
            let dw_cur = dyn_w[h * k];
            for d in 0..head_dim {
                let c = h * head_dim + d;
                let sw = &static_w[c * k..(c + 1) * k];
                let mut acc = (sw[hist_slots] + dw_cur) * x[c];
                for t in 0..hist_slots {
                    // `t = 0` is oldest (`lag = k - 1 = 3`); `t = hist_slots - 1` is `t - 1` (`lag = 1`).
                    let lag = hist_slots - t;
                    let dw_t = dyn_w[h * k + lag];
                    acc += (sw[t] + dw_t) * self.history[t * c_dim + c];
                }
                out[c] = (x[c] + acc) * inv_scale;
            }
        }

        if hist_slots > 1 {
            self.history.copy_within(c_dim.., 0);
        }
        let last_off = (hist_slots - 1) * c_dim;
        self.history[last_off..last_off + c_dim].copy_from_slice(x);
    }
}
