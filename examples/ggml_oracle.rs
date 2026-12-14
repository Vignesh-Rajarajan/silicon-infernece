//! Bit-exactness oracle for `quant::int_dot`: calls the installed `libggml-cpu`'s own
//! `from_float` (activation quantization) and `vec_dot` kernels through FFI on real weight rows
//! of the model, and compares them with our integer kernels bit-for-bit.
//!
//! Usage: SILICON_INFER_MODEL=... cargo run --release --example ggml_oracle [-- <ggml-cpu.so>]
//! Override library via CLI arg 1 or `$GGML_CPU_LIB`; otherwise auto-discovers Homebrew `ggml`.
use silicon_infer::config::resolve_model_path;
use silicon_infer::gguf::{GgmlType, GgufFile};
use silicon_infer::mmap::MmapFile;
use silicon_infer::quant::{self, int_dot};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};

extern "C" {
    fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, sym: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

type FromFloat = unsafe extern "C" fn(*const f32, *mut c_void, i64);
type VecDot = unsafe extern "C" fn(i32, *mut f32, usize, *const c_void, usize, *const c_void, usize, i32);

#[repr(C)]
struct TraitsCpu {
    from_float: Option<FromFloat>,
    vec_dot: Option<VecDot>,
    vec_dot_type: c_int,
    nrows: i64,
}

struct Ggml {
    traits: unsafe extern "C" fn(c_int) -> *const TraitsCpu,
}

impl Ggml {
    fn load(path: &str) -> Ggml {
        unsafe {
            let c = CString::new(path).unwrap();
            let h = dlopen(c.as_ptr(), 2 | 8); // RTLD_NOW | RTLD_GLOBAL
            if h.is_null() {
                panic!("dlopen {path}: {}", CStr::from_ptr(dlerror()).to_string_lossy());
            }
            let sym = |n: &str| {
                let p = dlsym(h, CString::new(n).unwrap().as_ptr());
                assert!(!p.is_null(), "missing symbol {n}");
                p
            };
            let init: unsafe extern "C" fn() = std::mem::transmute(sym("ggml_cpu_init"));
            init();
            Ggml { traits: std::mem::transmute(sym("ggml_get_type_traits_cpu")) }
        }
    }

    /// Returns (ggml result, ggml-quantized activation bytes).
    fn dot(&self, ty: GgmlType, row: &[u8], x: &[f32]) -> (f32, Vec<u8>) {
        unsafe {
            let t = &*(self.traits)(ty as c_int);
            let vt = &*(self.traits)(t.vec_dot_type);
            let (be, bb) = match gguf_type(t.vec_dot_type) {
                GgmlType::Q8K => (256, 292),
                other => quant::block_layout(other).expect("vec_dot_type layout"),
            };
            let mut q = vec![0u8; x.len() / be * bb];
            (vt.from_float.expect("from_float"))(x.as_ptr(), q.as_mut_ptr() as *mut c_void, x.len() as i64);
            let mut s = 0.0f32;
            (t.vec_dot.expect("vec_dot"))(x.len() as i32, &mut s, 0, row.as_ptr() as *const c_void, 0, q.as_ptr() as *const c_void, 0, 1);
            (s, q)
        }
    }
}

fn gguf_type(id: c_int) -> GgmlType {
    match id {
        8 => GgmlType::Q8_0,
        15 => GgmlType::Q8K,
        other => panic!("unexpected vec_dot_type {other}"),
    }
}

/// Our activation bytes, re-encoded in ggml's block layout for a byte comparison.
fn our_act_bytes(acts: &int_dot::QuantizedActs) -> Vec<u8> {
    let mut out = Vec::new();
    match acts {
        int_dot::QuantizedActs::Q8_0(bs) => {
            for b in bs {
                out.extend_from_slice(&quant::fp4::f32_to_f16(b.d).to_le_bytes());
                out.extend(b.qs.iter().map(|&q| q as u8));
            }
        }
        int_dot::QuantizedActs::Q8K(bs) => {
            for b in bs {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend(b.qs.iter().map(|&q| q as u8));
                for s in b.bsums {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Deterministic heavy-tailed activations (xorshift + Box-Muller, occasional outliers).
fn activations(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u1, u2) = (next().max(1e-12), next());
            let g = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let outlier = if next() < 0.01 { 8.0 } else { 1.0 };
            (g * outlier) as f32
        })
        .collect()
}

fn discover_ggml_cpu_lib() -> String {
    if let Ok(p) = std::env::var("GGML_CPU_LIB") {
        if !p.trim().is_empty() {
            return p;
        }
    }

    let mut search_roots = Vec::new();
    if let Ok(out) = std::process::Command::new("brew").args(["--prefix", "ggml"]).output() {
        if out.status.success() {
            let prefix = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !prefix.is_empty() {
                search_roots.push(std::path::PathBuf::from(prefix).join("libexec"));
            }
        }
    }
    for cellar in [
        std::env::var("HOMEBREW_PREFIX").ok().map(|p| std::path::PathBuf::from(p).join("Cellar/ggml")),
        Some(std::path::PathBuf::from("/opt/homebrew/Cellar/ggml")),
        Some(std::path::PathBuf::from("/usr/local/Cellar/ggml")),
    ]
    .into_iter()
    .flatten()
    {
        if let Ok(rd) = std::fs::read_dir(&cellar) {
            let mut vers: Vec<_> = rd.filter_map(|e| e.ok()).map(|e| e.path().join("libexec")).collect();
            vers.sort();
            vers.reverse();
            search_roots.extend(vers);
        }
    }

    for dir in search_roots {
        if let Ok(rd) = std::fs::read_dir(&dir) {
            let mut libs: Vec<_> = rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("libggml-cpu") && (n.ends_with(".so") || n.ends_with(".dylib")))
                        .unwrap_or(false)
                })
                .collect();
            libs.sort();
            if let Some(found) = libs.pop() {
                return found.to_string_lossy().into_owned();
            }
        }
    }

    panic!(
        "Could not locate libggml-cpu shared library. Pass it as arg 1 or set $GGML_CPU_LIB."
    );
}

fn main() {
    let lib = std::env::args().nth(1).unwrap_or_else(discover_ggml_cpu_lib);
    let ggml = Ggml::load(&lib);
    let model = resolve_model_path(None, None).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let g = GgufFile::open(&model, false).unwrap();
    let m = MmapFile::open(&model).unwrap();
    println!("oracle: {lib}");

    // One representative tensor per quantized weight type.
    let mut by_type: BTreeMap<String, (GgmlType, String)> = BTreeMap::new();
    for t in g.tensors.iter() {
        if int_dot::quantize_for(t.ggml_type, &vec![0.0; 256 * 9]).is_some() {
            by_type.entry(format!("{:?}", t.ggml_type)).or_insert((t.ggml_type, t.name.clone()));
        }
    }

    let mut all_ok = true;
    for (tyname, (ty, name)) in &by_type {
        let (bytes, info) = m.tensor_by_name(&g, name).unwrap();
        let in_dim = info.dims[0] as usize;
        let rb = quant::row_byte_len(*ty, in_dim);
        let n_rows = (bytes.len() / rb).min(256);
        let (mut exact, mut act_exact, mut old_exact, mut total) = (0, 0, 0, 0);
        let mut worst = 0.0f64;
        for seed in 1..=4u64 {
            let x = activations(in_dim, seed);
            let acts = int_dot::quantize_for(*ty, &x).unwrap();
            let ours_q = our_act_bytes(&acts);
            let mut x_emu = vec![0.0f32; in_dim];
            quant::act_quant::emulate_activation_for_weight(*ty, &x, &mut x_emu);
            for r in 0..n_rows {
                let row = &bytes[r * rb..(r + 1) * rb];
                let (want, q) = ggml.dot(*ty, row, &x);
                let got = int_dot::vec_dot(*ty, row, &acts);
                let old = quant::dot_row(*ty, row, &x_emu);
                total += 1;
                exact += (got.to_bits() == want.to_bits()) as usize;
                old_exact += (old.to_bits() == want.to_bits()) as usize;
                act_exact += (ours_q == q) as usize;
                let rel = ((got - want).abs() / want.abs().max(1e-30)) as f64;
                worst = worst.max(rel);
            }
        }
        let ok = exact == total;
        all_ok &= ok;
        println!(
            "{:7} {:28} int_dot bit-exact {:4}/{:4}  act-bytes {:4}/{:4}  (old dequant path {:4}/{:4})  worst rel {:.1e} {}",
            tyname, name, exact, total, act_exact, total, old_exact, total, worst, if ok { "OK" } else { "MISMATCH" }
        );
    }
    println!("{}", if all_ok { "ALL BIT-EXACT" } else { "MISMATCHES PRESENT" });
}
