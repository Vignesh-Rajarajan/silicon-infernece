use std::io;

use crate::gguf::GgufFile;

/// Strongly-typed Inkling-2-Mini (`inkling2_loop`) architecture configuration
/// parsed directly from GGUF metadata keys.
#[derive(Debug, Clone)]
pub struct Inkling2Config {
    pub name: String,
    pub block_count: usize,
    pub context_length: usize,
    pub embedding_length: usize,
    pub vocab_size: usize,
    pub vocab_size_unpadded: usize,
    pub rms_norm_eps: f32,

    // Attention
    pub head_count: Vec<usize>,
    pub head_count_kv: Vec<usize>,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub relative_length: usize,
    pub relative_extent: usize,
    pub qk_clip: f32,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub shortconv_l_cache: usize,
    pub attn_res_block_size: usize,

    // MoE
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_length: usize,
    pub expert_weights_scale: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcapping: f32,

    // Loop
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub loop_gate_rank: usize,
    pub loop_varying: bool,
}

impl Inkling2Config {
    pub fn from_gguf(gguf: &GgufFile) -> io::Result<Self> {
        let arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if arch != "inkling2_loop" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Expected architecture 'inkling2_loop', found '{arch}'"),
            ));
        }

        let get_u = |k: &str| -> io::Result<usize> {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or_else(|| missing_key(k))
        };
        let get_f = |k: &str| -> io::Result<f32> {
            gguf.metadata
                .get(k)
                .and_then(|v| v.as_f32())
                .ok_or_else(|| missing_key(k))
        };

        let head_count = gguf
            .metadata
            .get("inkling2_loop.attention.head_count")
            .and_then(|v| v.as_u32_vec())
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .ok_or_else(|| missing_key("inkling2_loop.attention.head_count"))?;

        let head_count_kv = gguf
            .metadata
            .get("inkling2_loop.attention.head_count_kv")
            .and_then(|v| v.as_u32_vec())
            .map(|v| v.into_iter().map(|x| x as usize).collect())
            .ok_or_else(|| missing_key("inkling2_loop.attention.head_count_kv"))?;

        let sliding_window_pattern = gguf
            .metadata
            .get("inkling2_loop.attention.sliding_window_pattern")
            .and_then(|v| v.as_bool_vec())
            .ok_or_else(|| missing_key("inkling2_loop.attention.sliding_window_pattern"))?;

        let name = gguf
            .metadata
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("Inkling-2-Mini")
            .to_string();

        Ok(Self {
            name,
            block_count: get_u("inkling2_loop.block_count")?,
            context_length: get_u("inkling2_loop.context_length")?,
            embedding_length: get_u("inkling2_loop.embedding_length")?,
            vocab_size: get_u("inkling2_loop.vocab_size")?,
            vocab_size_unpadded: get_u("inkling2_loop.vocab_size_unpadded")?,
            rms_norm_eps: get_f("inkling2_loop.attention.layer_norm_rms_epsilon")?,
            head_count,
            head_count_kv,
            head_dim: get_u("inkling2_loop.attention.key_length")?,
            sliding_window: get_u("inkling2_loop.attention.sliding_window")?,
            sliding_window_pattern,
            relative_length: get_u("inkling2_loop.attention.relative_length")?,
            relative_extent: get_u("inkling2_loop.attention.relative_extent")?,
            qk_clip: get_f("inkling2_loop.attention.qk_clip")?,
            relative_clip: get_f("inkling2_loop.attention.relative_clip")?,
            log_scale_floor: get_u("inkling2_loop.attention.log_scale_floor")?,
            log_scale_alpha: get_f("inkling2_loop.attention.log_scale_alpha")?,
            shortconv_l_cache: get_u("inkling2_loop.shortconv.l_cache")?,
            attn_res_block_size: get_u("inkling2_loop.attn_res.block_size")?,
            expert_count: get_u("inkling2_loop.expert_count")?,
            expert_used_count: get_u("inkling2_loop.expert_used_count")?,
            expert_ffn_length: get_u("inkling2_loop.expert_feed_forward_length")?,
            expert_weights_scale: get_f("inkling2_loop.expert_weights_scale")?,
            situ_beta: get_f("inkling2_loop.activation.situ_beta")?,
            situ_linear_beta: get_f("inkling2_loop.activation.situ_linear_beta")?,
            final_logit_softcapping: get_f("inkling2_loop.final_logit_softcapping")?,
            loop_start: get_u("inkling2_loop.loop.start")?,
            loop_end: get_u("inkling2_loop.loop.end")?,
            loop_count: get_u("inkling2_loop.loop.count")?,
            loop_gate_rank: get_u("inkling2_loop.loop.gate_rank")?,
            loop_varying: gguf
                .metadata
                .get("inkling2_loop.loop.varying")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        })
    }

    /// Total effective layer visits per token (prelude + core * loop_count + coda).
    pub fn total_visits(&self) -> usize {
        let prelude = self.loop_start;
        let core = (self.loop_end - self.loop_start) * self.loop_count;
        let coda = self.block_count - self.loop_end;
        prelude + core + coda
    }

    /// Returns the execution schedule: Vec<(physical_layer_idx, loop_pass_idx)>.
    pub fn execution_schedule(&self) -> Vec<(usize, usize)> {
        let mut sched = Vec::with_capacity(self.total_visits());
        for l in 0..self.loop_start {
            sched.push((l, 0));
        }
        for pass in 0..self.loop_count {
            for l in self.loop_start..self.loop_end {
                sched.push((l, pass));
            }
        }
        for l in self.loop_end..self.block_count {
            sched.push((l, 0));
        }
        sched
    }
}

fn missing_key(key: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("Missing required GGUF metadata key: {key}"),
    )
}
