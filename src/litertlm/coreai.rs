//! Rust FFI to the Swift Core AI bridge (`swift/CoreAIBridge.swift`).

use std::io;
use std::path::Path;

#[cfg(all(target_os = "macos", silicon_coreai))]
use std::ffi::CString;
#[cfg(all(target_os = "macos", silicon_coreai))]
use std::ptr;

#[cfg(all(target_os = "macos", silicon_coreai))]
extern "C" {
    fn coreai_model_load(aimodel_dir: *const std::os::raw::c_char) -> *mut std::ffi::c_void;
    fn coreai_kv_cache(model: *mut std::ffi::c_void, index: i32, count: *mut usize) -> *mut u16;
    fn coreai_model_free(ptr: *mut std::ffi::c_void);
    fn coreai_run_prefill_128(
        model: *mut std::ffi::c_void,
        embeddings: *const f32,
        mask_global: *const f32,
        mask_local: *const f32,
        ple: *const f32,
        pos_cos: *const f32,
        pos_local_cos: *const f32,
        pos_local_sin: *const f32,
        pos_sin: *const f32,
        out_k0: *mut u16,
        out_k1: *mut u16,
        out_v0: *mut u16,
        out_v1: *mut u16,
    ) -> i32;
    fn coreai_run_decode(
        model: *mut std::ffi::c_void,
        embeddings: *const f32,
        mask_global: *const f32,
        mask_local: *const f32,
        ple: *const f32,
        pos_cos: *const f32,
        pos_local_cos: *const f32,
        pos_local_sin: *const f32,
        pos_sin: *const f32,
        out_k0: *mut u16,
        out_k1: *mut u16,
        out_v0: *mut u16,
        out_v1: *mut u16,
        logits_out: *mut f32,
    ) -> i32;
}

pub struct CoreAiModel {
    ptr: *mut std::ffi::c_void,
}

unsafe impl Send for CoreAiModel {}

impl CoreAiModel {
    pub fn load(aimodel_dir: &Path) -> io::Result<Self> {
        #[cfg(all(target_os = "macos", silicon_coreai))]
        {
            let c = CString::new(aimodel_dir.to_string_lossy().as_bytes()).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "aimodel path contains NUL")
            })?;
            let ptr = unsafe { coreai_model_load(c.as_ptr()) };
            if ptr.is_null() {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    "Core AI failed to load the Gemma 4 .aimodel on the Neural Engine",
                ));
            }
            Ok(Self { ptr })
        }
        #[cfg(not(all(target_os = "macos", silicon_coreai)))]
        {
            let _ = aimodel_dir;
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "Core AI ANE decode requires macOS 27+ and a successful Swift bridge build",
            ))
        }
    }

    /// The KV caches `[k_local, k_global, v_local, v_global]`, which `prefill_128` and `decode`
    /// read. They live in IOSurfaces owned by the bridge; the exclusive borrow keeps the views
    /// from outliving the next run.
    pub fn kv_caches(&mut self) -> [&mut [u16]; 4] {
        #[cfg(all(target_os = "macos", silicon_coreai))]
        {
            std::array::from_fn(|i| {
                let mut len = 0;
                // SAFETY: the handle is live, and the four surfaces are distinct, `len` elements
                // long, locked for CPU access between runs and freed only with the handle.
                unsafe {
                    let data = coreai_kv_cache(self.ptr, i as i32, &mut len);
                    std::slice::from_raw_parts_mut(data, len)
                }
            })
        }
        #[cfg(not(all(target_os = "macos", silicon_coreai)))]
        {
            Default::default()
        }
    }

    pub fn prefill_128(&self, inputs: &PrefillInputs<'_>, outputs: &mut PrefillOutputs<'_>) -> io::Result<()> {
        #[cfg(all(target_os = "macos", silicon_coreai))]
        {
            let rc = unsafe {
                coreai_run_prefill_128(
                    self.ptr,
                    inputs.embeddings.as_ptr(),
                    inputs.mask_global.as_ptr(),
                    inputs.mask_local.as_ptr(),
                    inputs.ple.as_ptr(),
                    inputs.pos_cos.as_ptr(),
                    inputs.pos_local_cos.as_ptr(),
                    inputs.pos_local_sin.as_ptr(),
                    inputs.pos_sin.as_ptr(),
                    outputs.k0.as_mut_ptr(),
                    outputs.k1.as_mut_ptr(),
                    outputs.v0.as_mut_ptr(),
                    outputs.v1.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("Core AI prefill_128 failed ({rc})"),
                ));
            }
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", silicon_coreai)))]
        {
            let _ = (inputs, outputs);
            Err(io::Error::new(io::ErrorKind::Unsupported, "Core AI unavailable"))
        }
    }

    pub fn decode(&self, inputs: &DecodeInputs<'_>, outputs: &mut DecodeOutputs<'_>) -> io::Result<()> {
        #[cfg(all(target_os = "macos", silicon_coreai))]
        {
            let rc = unsafe {
                coreai_run_decode(
                    self.ptr,
                    inputs.embeddings.as_ptr(),
                    inputs.mask_global.as_ptr(),
                    inputs.mask_local.as_ptr(),
                    inputs.ple.as_ptr(),
                    inputs.pos_cos.as_ptr(),
                    inputs.pos_local_cos.as_ptr(),
                    inputs.pos_local_sin.as_ptr(),
                    inputs.pos_sin.as_ptr(),
                    outputs.k0.as_mut_ptr(),
                    outputs.k1.as_mut_ptr(),
                    outputs.v0.as_mut_ptr(),
                    outputs.v1.as_mut_ptr(),
                    outputs.logits.as_mut_ptr(),
                )
            };
            if rc != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("Core AI decode failed ({rc})"),
                ));
            }
            Ok(())
        }
        #[cfg(not(all(target_os = "macos", silicon_coreai)))]
        {
            let _ = (inputs, outputs);
            Err(io::Error::new(io::ErrorKind::Unsupported, "Core AI unavailable"))
        }
    }
}

impl Drop for CoreAiModel {
    fn drop(&mut self) {
        #[cfg(all(target_os = "macos", silicon_coreai))]
        unsafe {
            if !self.ptr.is_null() {
                coreai_model_free(self.ptr);
                self.ptr = ptr::null_mut();
            }
        }
    }
}

pub struct PrefillInputs<'a> {
    pub embeddings: &'a [f32],
    pub mask_global: &'a [f32],
    pub mask_local: &'a [f32],
    pub ple: &'a [f32],
    pub pos_cos: &'a [f32],
    pub pos_local_cos: &'a [f32],
    pub pos_local_sin: &'a [f32],
    pub pos_sin: &'a [f32],
}

pub struct PrefillOutputs<'a> {
    pub k0: &'a mut [u16],
    pub k1: &'a mut [u16],
    pub v0: &'a mut [u16],
    pub v1: &'a mut [u16],
}

pub struct DecodeInputs<'a> {
    pub embeddings: &'a [f32],
    pub mask_global: &'a [f32],
    pub mask_local: &'a [f32],
    pub ple: &'a [f32],
    pub pos_cos: &'a [f32],
    pub pos_local_cos: &'a [f32],
    pub pos_local_sin: &'a [f32],
    pub pos_sin: &'a [f32],
}

pub struct DecodeOutputs<'a> {
    pub k0: &'a mut [u16],
    pub k1: &'a mut [u16],
    pub v0: &'a mut [u16],
    pub v1: &'a mut [u16],
    pub logits: &'a mut [f32],
}
