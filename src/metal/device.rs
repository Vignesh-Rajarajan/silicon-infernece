//! Metal device, command queue, shader library loading, and compute pipeline cache.

use std::collections::HashMap;
use std::io;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSString, NSURL};
use objc2_metal::{
    MTLCommandQueue, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLSize,
};

use crate::gguf::GgmlType;

const DEQUANT_SRC: &str = include_str!("../../kernels/dequant.metal");
const OPS_SRC: &str = include_str!("../../kernels/ops.metal");
const MOE_SRC: &str = include_str!("../../kernels/moe.metal");
const ATTN_SRC: &str = include_str!("../../kernels/attention.metal");
const PREFILL_SRC: &str = include_str!("../../kernels/prefill.metal");
const LLAMA_SRC: &str = include_str!("../../kernels/llama.metal");
const QWEN35_SRC: &str = include_str!("../../kernels/qwen35.metal");

pub type Pipeline = Retained<ProtocolObject<dyn MTLComputePipelineState>>;

pub struct MetalDevice {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pipelines: HashMap<String, Pipeline>,
}

impl MetalDevice {
    /// Initializes the system default Apple Silicon GPU, loads the compiled `.metallib`
    /// (falling back to runtime `newLibraryWithSource` if `xcrun metal` was unavailable at
    /// build time), and pre-compiles all compute pipelines needed by Inkling-2-Mini.
    pub fn new() -> io::Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "No Metal GPU device available")
        })?;
        let queue = device.newCommandQueue().ok_or_else(|| {
            io::Error::other("Failed to create Metal command queue")
        })?;

        let library = load_library(&device)?;

        let mut me = Self {
            device,
            queue,
            library,
            pipelines: HashMap::new(),
        };
        me.precompile_all()?;
        Ok(me)
    }

    /// Returns the human-readable Metal device name (e.g. `"Apple M2"`).
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Maximum single `MTLBuffer` length supported by this device (in bytes).
    pub fn max_buffer_length(&self) -> usize {
        self.device.maxBufferLength()
    }

    /// Fetches a precompiled pipeline state by kernel function name.
    pub fn pipeline(&self, name: &str) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipelines
            .get(name)
            .unwrap_or_else(|| panic!("Missing Metal compute pipeline '{name}'"))
    }

    /// Returns the `matvec_*` pipeline for a given `GgmlType`.
    pub fn matvec_pipeline(&self, ty: GgmlType) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(matvec_kernel_name(ty))
    }

    /// Returns the `moe_gate_up_*` pipeline for a given `GgmlType`.
    pub fn moe_gate_up_pipeline(
        &self,
        ty: GgmlType,
    ) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(moe_gate_up_kernel_name(ty))
    }

    /// Returns the `moe_down_*` pipeline for a given `GgmlType`.
    pub fn moe_down_pipeline(&self, ty: GgmlType) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(moe_down_kernel_name(ty))
    }

    /// Returns the weight-once batched `gemm_*` pipeline for a given `GgmlType`.
    pub fn gemm_pipeline(&self, ty: GgmlType) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(gemm_kernel_name(ty))
    }

    /// Returns the `gemm_t8_*` pipeline, the small-batch variant of `gemm_*`.
    pub fn gemm_t8_pipeline(&self, ty: GgmlType) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(&gemm_t8_kernel_name(ty))
    }

    /// Returns the expert-grouped `moe_gate_up_grp_*` pipeline for a given `GgmlType`.
    pub fn moe_gate_up_grp_pipeline(
        &self,
        ty: GgmlType,
    ) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(moe_gate_up_grp_kernel_name(ty))
    }

    /// Returns the expert-grouped `moe_down_grp_*` pipeline for a given `GgmlType`.
    pub fn moe_down_grp_pipeline(
        &self,
        ty: GgmlType,
    ) -> &ProtocolObject<dyn MTLComputePipelineState> {
        self.pipeline(moe_down_grp_kernel_name(ty))
    }

    fn precompile_all(&mut self) -> io::Result<()> {
        let fixed_names = [
            "embed_lookup_iq4_xs",
            "rmsnorm_f32",
            "copy_vec_f32",
            "add_inplace_f32",
            "softcap_inplace_f32",
            "static_sconv_f32",
            "dynamic_sconv_f32",
            "attn_res_mix_f32",
            "loop_ctrl_down_f16",
            "loop_ctrl_apply_f16",
            "moe_router_scores_f16",
            "moe_router_top8_select_f32",
            "moe_reduce_topk_f32",
            "prepare_qkvr_and_append_kv_f32",
            "decode_attention_f32",
            "fa_gqa_block_f32",
            "fa_gqa_tiled_128",
            "fa_gqa_tiled_256",
            "fa_ring_block_f32",
            "fa_merge_f32",
            "fa_merge_sink_gate_f32",
            // Step 3: Batched prefill kernels
            "embed_lookup_batch_iq4_xs",
            "rmsnorm_batch_f32",
            "static_sconv_batch_f32",
            "dynamic_sconv_batch_f32",
            "attn_res_mix_batch_f32",
            "loop_ctrl_down_batch_f16",
            "loop_ctrl_apply_batch_f16",
            "moe_router_scores_batch_f16",
            "moe_router_top8_batch_f32",
            "moe_build_buckets_u32",
            "moe_reduce_topk_batch_f32",
            "prepare_qkvr_and_append_kv_batch_f32",
            "prefill_attention_f32",
            // Standard Transformer kernels (Llama / Qwen2 / Qwen3 / Mistral)
            "add_bias_f32",
            "head_rmsnorm_f32",
            "rope_f32",
            "kv_append_f16",
            "llama_gqa_attention_f32",
            "swiglu_f32",
            // Qwen 3.5 hybrid kernels
            "qwen35_conv1d_silu_f32",
            "qwen35_split_qkv_f32",
            "qwen35_l2_norm_f32",
            "qwen35_deltanet_f32",
            "qwen35_gated_rmsnorm_f32",
            "qwen35_split_q_gate_f32",
            "qwen35_mul_sigmoid_gate_f32",
            "qwen35_alpha_beta_q8_0",
            "matvec_gu_swiglu_q4_k",
            "matvec_gu_swiglu_q6_k",
            "matvec_gu_swiglu_iq4_xs",
            "matvec_gu_swiglu_iq3_xxs",
            "matvec_gu_swiglu_iq3_s",
            "matvec_gu_swiglu_iq2_xxs",
            "matvec_gu_swiglu_iq2_xs",
            "matvec_gu_swiglu_iq2_s",
            "matvec_gu_swiglu_iq1_s",
            "matvec_gu_swiglu_iq1_m",
            // Multi-vector matvec prototype
            "multivec2_iq2_xxs",
        ];
        for name in fixed_names {
            self.compile_one(name)?;
        }

        let dense_types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2_0,
            GgmlType::NVFP4,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::IQ3XXS,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::IQ3S,
        ];
        for ty in dense_types {
            self.compile_one(matvec_kernel_name(ty))?;
            self.compile_one(gemm_kernel_name(ty))?;
            self.compile_one(&gemm_t8_kernel_name(ty))?;
        }

        let moe_types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::Q8_0,
            GgmlType::Q2_0,
            GgmlType::NVFP4,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4XS,
            GgmlType::IQ3XXS,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ1S,
        ];
        for ty in moe_types {
            self.compile_one(moe_gate_up_kernel_name(ty))?;
            self.compile_one(moe_down_kernel_name(ty))?;
            self.compile_one(moe_gate_up_grp_kernel_name(ty))?;
            self.compile_one(moe_down_grp_kernel_name(ty))?;
        }
        Ok(())
    }

    /// Builds one more pipeline; for prototypes that only a benchmark or test dispatches.
    pub fn compile_one(&mut self, name: &str) -> io::Result<()> {
        let ns_name = NSString::from_str(name);
        let func = self.library.newFunctionWithName(&ns_name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("Metal function '{name}' not found in library"),
            )
        })?;
        let pso = self
            .device
            .newComputePipelineStateWithFunction_error(&func)
            .map_err(|e| {
                io::Error::other(format!(
                    "Failed to build pipeline '{name}': {}",
                    e.localizedDescription()
                ))
            })?;
        self.pipelines.insert(name.to_string(), pso);
        Ok(())
    }
}

fn load_library(
    device: &ProtocolObject<dyn MTLDevice>,
) -> io::Result<Retained<ProtocolObject<dyn MTLLibrary>>> {
    if let Some(path) = option_env!("SILICON_INFER_METALLIB") {
        if std::path::Path::new(path).exists() {
            let ns_path = NSString::from_str(path);
            let url = NSURL::fileURLWithPath(&ns_path);
            if let Ok(lib) = device.newLibraryWithURL_error(&url) {
                return Ok(lib);
            }
        }
    }

    // Fallback: compile concatenated Metal source at runtime via Metal's JIT compiler.
    let mut full_src = String::with_capacity(
        DEQUANT_SRC.len()
            + OPS_SRC.len()
            + MOE_SRC.len()
            + ATTN_SRC.len()
            + PREFILL_SRC.len()
            + LLAMA_SRC.len()
            + QWEN35_SRC.len()
            + 96,
    );
    full_src.push_str(DEQUANT_SRC);
    full_src.push('\n');
    full_src.push_str(OPS_SRC);
    full_src.push('\n');
    full_src.push_str(MOE_SRC);
    full_src.push('\n');
    full_src.push_str(ATTN_SRC);
    full_src.push('\n');
    full_src.push_str(PREFILL_SRC);
    full_src.push('\n');
    full_src.push_str(LLAMA_SRC);
    full_src.push('\n');
    full_src.push_str(QWEN35_SRC);

    let ns_src = NSString::from_str(&full_src);
    device
        .newLibraryWithSource_options_error(&ns_src, None)
        .map_err(|e| {
            io::Error::other(format!(
                "Metal shader compilation failed:\n{}",
                e.localizedDescription()
            ))
        })
}

pub fn matvec_kernel_name(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "matvec_f32",
        GgmlType::F16 => "matvec_f16",
        GgmlType::BF16 => "matvec_bf16",
        GgmlType::Q4_0 => "matvec_q4_0",
        GgmlType::Q4_1 => "matvec_q4_1",
        GgmlType::Q5_0 => "matvec_q5_0",
        GgmlType::Q5_1 => "matvec_q5_1",
        GgmlType::Q8_0 => "matvec_q8_0",
        GgmlType::Q2_0 => "matvec_q2_0",
        GgmlType::NVFP4 => "matvec_nvfp4",
        GgmlType::Q2K => "matvec_q2_k",
        GgmlType::Q3K => "matvec_q3_k",
        GgmlType::Q4K => "matvec_q4_k",
        GgmlType::Q5K => "matvec_q5_k",
        GgmlType::Q6K => "matvec_q6_k",
        GgmlType::IQ4NL => "matvec_iq4_nl",
        GgmlType::IQ4XS => "matvec_iq4_xs",
        GgmlType::IQ3XXS => "matvec_iq3_xxs",
        GgmlType::IQ2XXS => "matvec_iq2_xxs",
        GgmlType::IQ2XS => "matvec_iq2_xs",
        GgmlType::IQ2S => "matvec_iq2_s",
        GgmlType::IQ1S => "matvec_iq1_s",
        GgmlType::IQ1M => "matvec_iq1_m",
        GgmlType::IQ3S => "matvec_iq3_s",
        other => panic!("Unsupported Metal matvec GgmlType: {other:?}"),
    }
}

/// Optional fused gate+up+SwiGLU decode kernel name for matching `ffn_gate`/`ffn_up` types.
pub fn matvec_gu_swiglu_kernel_name(ty: GgmlType) -> Option<&'static str> {
    Some(match ty {
        GgmlType::Q4K => "matvec_gu_swiglu_q4_k",
        GgmlType::Q6K => "matvec_gu_swiglu_q6_k",
        GgmlType::IQ4XS => "matvec_gu_swiglu_iq4_xs",
        GgmlType::IQ3XXS => "matvec_gu_swiglu_iq3_xxs",
        GgmlType::IQ3S => "matvec_gu_swiglu_iq3_s",
        GgmlType::IQ2XXS => "matvec_gu_swiglu_iq2_xxs",
        GgmlType::IQ2XS => "matvec_gu_swiglu_iq2_xs",
        GgmlType::IQ2S => "matvec_gu_swiglu_iq2_s",
        GgmlType::IQ1S => "matvec_gu_swiglu_iq1_s",
        GgmlType::IQ1M => "matvec_gu_swiglu_iq1_m",
        _ => return None,
    })
}

/// Number of output rows computed per 128-thread threadgroup by `matvec_*` kernels.
pub fn matvec_rows_per_tg(ty: GgmlType) -> usize {
    if matches!(
        ty,
        GgmlType::Q8_0
            | GgmlType::Q2K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::IQ4XS
            | GgmlType::IQ3XXS
            | GgmlType::IQ3S
            | GgmlType::IQ2XXS
            | GgmlType::IQ2XS
            | GgmlType::IQ2S
            | GgmlType::IQ1S
            | GgmlType::IQ1M
    ) {
        16
    } else {
        8
    }
}

pub fn moe_gate_up_kernel_name(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "moe_gate_up_f32",
        GgmlType::F16 => "moe_gate_up_f16",
        GgmlType::BF16 => "moe_gate_up_bf16",
        GgmlType::Q8_0 => "moe_gate_up_q8_0",
        GgmlType::Q2_0 => "moe_gate_up_q2_0",
        GgmlType::NVFP4 => "moe_gate_up_nvfp4",
        GgmlType::Q4K => "moe_gate_up_q4_k",
        GgmlType::Q5K => "moe_gate_up_q5_k",
        GgmlType::Q6K => "moe_gate_up_q6_k",
        GgmlType::IQ4XS => "moe_gate_up_iq4_xs",
        GgmlType::IQ3XXS => "moe_gate_up_iq3_xxs",
        GgmlType::IQ2XXS => "moe_gate_up_iq2_xxs",
        GgmlType::IQ2XS => "moe_gate_up_iq2_xs",
        GgmlType::IQ2S => "moe_gate_up_iq2_s",
        GgmlType::IQ1S => "moe_gate_up_iq1_s",
        other => panic!("Unsupported Metal MoE gate_up GgmlType: {other:?}"),
    }
}

pub fn moe_down_kernel_name(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "moe_down_f32",
        GgmlType::F16 => "moe_down_f16",
        GgmlType::BF16 => "moe_down_bf16",
        GgmlType::Q8_0 => "moe_down_q8_0",
        GgmlType::Q2_0 => "moe_down_q2_0",
        GgmlType::NVFP4 => "moe_down_nvfp4",
        GgmlType::Q4K => "moe_down_q4_k",
        GgmlType::Q5K => "moe_down_q5_k",
        GgmlType::Q6K => "moe_down_q6_k",
        GgmlType::IQ4XS => "moe_down_iq4_xs",
        GgmlType::IQ3XXS => "moe_down_iq3_xxs",
        GgmlType::IQ2XXS => "moe_down_iq2_xxs",
        GgmlType::IQ2XS => "moe_down_iq2_xs",
        GgmlType::IQ2S => "moe_down_iq2_s",
        GgmlType::IQ1S => "moe_down_iq1_s",
        other => panic!("Unsupported Metal MoE down GgmlType: {other:?}"),
    }
}

/// Output rows (`n_out`) and tokens covered by one `gemm_*` threadgroup. Must match
/// `DEFINE_GEMM_SM_KERNEL` in `kernels/prefill.metal`.
pub const GEMM_TILE_ROWS: usize = 64;
pub const GEMM_TILE_TOKENS: usize = 32;
/// Threads per `gemm_*` threadgroup (4 simdgroups).
pub const GEMM_TG_THREADS: usize = 128;

/// Threadgroup grid for one `gemm_*` dispatch of `[t_len, n_in] x [n_in, n_out]`.
pub fn gemm_grid(n_out: usize, t_len: usize) -> MTLSize {
    MTLSize {
        width: n_out.div_ceil(GEMM_TILE_ROWS),
        height: t_len.div_ceil(GEMM_TILE_TOKENS),
        depth: 1,
    }
}

/// Output rows and tokens covered by one `gemm_t8_*` threadgroup. Must match
/// `DEFINE_GEMM_T8_KERNEL` in `kernels/prefill.metal`.
pub const GEMM_T8_TILE_ROWS: usize = 128;
pub const GEMM_T8_TILE_TOKENS: usize = 8;

/// Threadgroup grid for one `gemm_t8_*` dispatch. Threads per group: `GEMM_TG_THREADS`.
pub fn gemm_t8_grid(n_out: usize, t_len: usize) -> MTLSize {
    MTLSize {
        width: n_out.div_ceil(GEMM_T8_TILE_ROWS),
        height: t_len.div_ceil(GEMM_T8_TILE_TOKENS),
        depth: 1,
    }
}

pub fn gemm_t8_kernel_name(ty: GgmlType) -> String {
    gemm_kernel_name(ty).replacen("gemm_", "gemm_t8_", 1)
}

pub fn gemm_kernel_name(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "gemm_f32",
        GgmlType::F16 => "gemm_f16",
        GgmlType::BF16 => "gemm_bf16",
        GgmlType::Q4_0 => "gemm_q4_0",
        GgmlType::Q4_1 => "gemm_q4_1",
        GgmlType::Q5_0 => "gemm_q5_0",
        GgmlType::Q5_1 => "gemm_q5_1",
        GgmlType::Q8_0 => "gemm_q8_0",
        GgmlType::Q2_0 => "gemm_q2_0",
        GgmlType::NVFP4 => "gemm_nvfp4",
        GgmlType::Q2K => "gemm_q2_k",
        GgmlType::Q3K => "gemm_q3_k",
        GgmlType::Q4K => "gemm_q4_k",
        GgmlType::Q5K => "gemm_q5_k",
        GgmlType::Q6K => "gemm_q6_k",
        GgmlType::IQ4NL => "gemm_iq4_nl",
        GgmlType::IQ4XS => "gemm_iq4_xs",
        GgmlType::IQ3XXS => "gemm_iq3_xxs",
        GgmlType::IQ2XXS => "gemm_iq2_xxs",
        GgmlType::IQ2XS => "gemm_iq2_xs",
        GgmlType::IQ2S => "gemm_iq2_s",
        GgmlType::IQ1S => "gemm_iq1_s",
        GgmlType::IQ1M => "gemm_iq1_m",
        GgmlType::IQ3S => "gemm_iq3_s",
        other => panic!("Unsupported Metal gemm GgmlType: {other:?}"),
    }
}


pub fn moe_gate_up_grp_kernel_name(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "moe_gate_up_grp_f32",
        GgmlType::F16 => "moe_gate_up_grp_f16",
        GgmlType::BF16 => "moe_gate_up_grp_bf16",
        GgmlType::Q8_0 => "moe_gate_up_grp_q8_0",
        GgmlType::Q2_0 => "moe_gate_up_grp_q2_0",
        GgmlType::NVFP4 => "moe_gate_up_grp_nvfp4",
        GgmlType::Q4K => "moe_gate_up_grp_q4_k",
        GgmlType::Q5K => "moe_gate_up_grp_q5_k",
        GgmlType::Q6K => "moe_gate_up_grp_q6_k",
        GgmlType::IQ4XS => "moe_gate_up_grp_iq4_xs",
        GgmlType::IQ3XXS => "moe_gate_up_grp_iq3_xxs",
        GgmlType::IQ2XXS => "moe_gate_up_grp_iq2_xxs",
        GgmlType::IQ2XS => "moe_gate_up_grp_iq2_xs",
        GgmlType::IQ2S => "moe_gate_up_grp_iq2_s",
        GgmlType::IQ1S => "moe_gate_up_grp_iq1_s",
        other => panic!("Unsupported Metal grouped MoE gate_up GgmlType: {other:?}"),
    }
}

pub fn moe_down_grp_kernel_name(ty: GgmlType) -> &'static str {
    match ty {
        GgmlType::F32 => "moe_down_grp_f32",
        GgmlType::F16 => "moe_down_grp_f16",
        GgmlType::BF16 => "moe_down_grp_bf16",
        GgmlType::Q8_0 => "moe_down_grp_q8_0",
        GgmlType::Q2_0 => "moe_down_grp_q2_0",
        GgmlType::NVFP4 => "moe_down_grp_nvfp4",
        GgmlType::Q4K => "moe_down_grp_q4_k",
        GgmlType::Q5K => "moe_down_grp_q5_k",
        GgmlType::Q6K => "moe_down_grp_q6_k",
        GgmlType::IQ4XS => "moe_down_grp_iq4_xs",
        GgmlType::IQ3XXS => "moe_down_grp_iq3_xxs",
        GgmlType::IQ2XXS => "moe_down_grp_iq2_xxs",
        GgmlType::IQ2XS => "moe_down_grp_iq2_xs",
        GgmlType::IQ2S => "moe_down_grp_iq2_s",
        GgmlType::IQ1S => "moe_down_grp_iq1_s",
        other => panic!("Unsupported Metal grouped MoE down GgmlType: {other:?}"),
    }
}
