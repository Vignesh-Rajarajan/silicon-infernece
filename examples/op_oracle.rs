//! Op-level bit-exactness check against a full llama.cpp graph dump (`dump_ref.sh -p "The"`):
//! each op is fed llama.cpp's exact input tensors and its output is compared bit-for-bit.
//! Usage: SILICON_INFER_MODEL=... cargo run --release --example op_oracle -- <dump_step_dir>
use silicon_infer::config::resolve_model_path;
use silicon_infer::gguf::GgufFile;
use silicon_infer::mmap::MmapFile;
use silicon_infer::quant;
use std::path::Path;

fn rd(dir: &Path, n: &str) -> Vec<f32> {
    let b = std::fs::read(dir.join(format!("{n}.bin"))).unwrap_or_else(|e| panic!("{n}: {e}"));
    let k = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    b[4 + 8 * k..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn report(name: &str, ours: &[f32], want: &[f32]) {
    let ex = ours.iter().zip(want).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
    let maxrel = ours.iter().zip(want).map(|(a, b)| ((a - b).abs() / b.abs().max(1e-30)) as f64).fold(0.0, f64::max);
    println!("{name:44} bit-exact {ex:5}/{:5}  max_rel {maxrel:.1e}", want.len());
}

fn main() {
    let dir_s = std::env::args().nth(1).expect("dump dir");
    let dir = Path::new(&dir_s);
    let model = resolve_model_path(None, None).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let g = GgufFile::open(&model, false).unwrap();
    let m = MmapFile::open(&model).unwrap();
    let f32w = |n: &str| {
        let (b, i) = m.tensor_by_name(&g, n).unwrap();
        let mut v = vec![0.0f32; i.num_elements() as usize];
        quant::dequantize_row(i.ggml_type, b, &mut v);
        v
    };
    let eps_cfg = silicon_infer::config::Inkling2Config::from_gguf(&g).unwrap().rms_norm_eps;

    // RMS_NORM variants.
    let embd = rd(dir, "embd");
    let want = rd(dir, "norm");
    let n = embd.len() as f32;
    let f32acc: f32 = embd.iter().map(|v| v * v).sum();
    let f64acc: f64 = embd.iter().map(|v| (v * v) as f64).sum();
    let v_ours: Vec<f32> = { let s = 1.0 / (f32acc / n + eps_cfg).sqrt(); embd.iter().map(|v| v * s).collect() };
    let v_f64: Vec<f32> = { let mean = (f64acc / n as f64) as f32; let s = 1.0 / (mean + eps_cfg).sqrt(); embd.iter().map(|v| v * s).collect() };
    report("RMS_NORM ours (f32 sum)", &v_ours, &want);
    report("RMS_NORM ggml-style (f64 sum, f32 mean)", &v_f64, &want);

    // MUL by weight.
    let w = f32w("token_embd_norm.weight");
    let out: Vec<f32> = want.iter().zip(&w).map(|(a, b)| a * b).collect();
    report("MUL norm * token_embd_norm", &out, &rd(dir, "node_23"));

    // Quantized matmul on exact input (repack vs vec_dot).
    let x = rd(dir, "node_25");
    for (wn, outn) in [("blk.0.attn_k.weight", "node_26"), ("blk.0.attn_v.weight", "node_38"), ("blk.0.attn_q.weight", "node_49")] {
        let (b, i) = m.tensor_by_name(&g, wn).unwrap();
        let od = i.dims[1] as usize;
        let mut o = vec![0.0f32; od];
        quant::matvec_with_emu(i.ggml_type, b, x.len(), od, &x, &mut o, true);
        report(&format!("MUL_MAT {wn} ({:?})", i.ggml_type), &o, &rd(dir, outn));
    }
}
