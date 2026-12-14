//! Runs our L1 `gate_up` kernel on llama.cpp's exact FFN input (`norm-1__1 * ffn_norm`) and
//! compares against llama.cpp's `ffn_moe_gate_up-1`, isolating kernel error from upstream drift.
//! Usage: cargo run --release --example moe_isolate -- <ref_step_dir> [layer]
use silicon_infer::{config::resolve_model_path, gguf::GgufFile, mmap::MmapFile, quant};
use std::path::Path;

fn read_ref(p: &Path) -> Vec<f32> {
    let b = std::fs::read(p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let n = u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize;
    let o = 4 + 8 * n;
    b[o..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let il: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let model = resolve_model_path(None, None).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        std::process::exit(1);
    });
    let g = GgufFile::open(&model, false).unwrap();
    let m = MmapFile::open(&model).unwrap();
    if std::env::var("SITU").is_ok() {
        situ_variants(dir, il);
        return;
    }
    if std::env::var("DOWN").is_ok() {
        down_variants(dir, il, &g, &m);
        return;
    }

    let (nw, ni) = m.tensor_by_name(&g, &format!("blk.{il}.ffn_norm.weight")).unwrap();
    let mut normw = vec![0.0f32; ni.num_elements() as usize];
    quant::dequantize_row(ni.ggml_type, nw, &mut normw);
    let unit = read_ref(&dir.join(format!("norm-{il}__1.bin")));
    let x: Vec<f32> = unit.iter().zip(&normw).map(|(a, b)| a * b).collect();

    let (gu, gi) = m.tensor_by_name(&g, &format!("blk.{il}.ffn_gate_up_exps.weight")).unwrap();
    let scale = g.tensor(&format!("blk.{il}.ffn_gate_up_exps.scale")).map(|_| {
        let (sb, si) = m.tensor_by_name(&g, &format!("blk.{il}.ffn_gate_up_exps.scale")).unwrap();
        let mut v = vec![0.0f32; si.num_elements() as usize];
        quant::dequantize_row(si.ggml_type, sb, &mut v);
        v
    });
    let d = x.len();
    let rows = 2304usize;
    let ebytes = rows * quant::row_byte_len(gi.ggml_type, d);
    let topk = read_ref(&dir.join(format!("ffn_moe_topk-{il}.bin")));
    let refgu = read_ref(&dir.join(format!("ffn_moe_gate_up-{il}.bin")));
    println!("type={:?} scale={}", gi.ggml_type, scale.is_some());
    for emu in [true, false] {
        let mut worst = 0.0f64;
        for (j, &e) in topk.iter().enumerate() {
            let e = e as usize;
            let mut out = vec![0.0f32; rows];
            quant::matvec_with_emu(gi.ggml_type, &gu[e * ebytes..(e + 1) * ebytes], d, rows, &x, &mut out, emu);
            if let Some(s) = &scale {
                out.iter_mut().for_each(|v| *v *= s[e]);
            }
            let r = &refgu[j * rows..(j + 1) * rows];
            let num: f64 = out.iter().zip(r).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            let den: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum();
            let rel = (num / den).sqrt();
            worst = worst.max(rel);
            println!("  emu={emu} expert {e:3}: rel_rms={rel:.2e}");
        }
        println!("emu={emu} worst rel_rms={worst:.2e}");
    }
}

/// L0 `down` isolation: feeds llama.cpp's exact `ffn_moe_situ-{il}` through our Q2_0 down kernel
/// with (A) post-matvec `.scale` multiply and (B) `.scale` folded into each block's f16 delta.
#[allow(dead_code)]
pub fn down_variants(dir: &Path, il: usize, g: &GgufFile, m: &MmapFile) {
    use quant::fp4::{f16_to_f32, f32_to_f16};
    let (db, di) = m.tensor_by_name(g, &format!("blk.{il}.ffn_down_exps.weight")).unwrap();
    let (sb, si) = m.tensor_by_name(g, &format!("blk.{il}.ffn_down_exps.scale")).unwrap();
    let mut sc = vec![0.0f32; si.num_elements() as usize];
    quant::dequantize_row(si.ggml_type, sb, &mut sc);
    let (ffn, d) = (1152usize, 2304usize);
    let rb = quant::row_byte_len(di.ggml_type, ffn);
    let eb = d * rb;
    let topk = read_ref(&dir.join(format!("ffn_moe_topk-{il}.bin")));
    let situ = read_ref(&dir.join(format!("ffn_moe_situ-{il}.bin")));
    let refd = read_ref(&dir.join(format!("ffn_moe_down-{il}.bin")));
    let rel = |a: &[f32], b: &[f32]| {
        let n: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        let dd: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
        (n / dd).sqrt()
    };
    println!("down type={:?}", di.ggml_type);
    for (j, &e) in topk.iter().enumerate() {
        let e = e as usize;
        let x = &situ[j * ffn..(j + 1) * ffn];
        let r = &refd[j * d..(j + 1) * d];
        let w = &db[e * eb..(e + 1) * eb];
        let mut a = vec![0.0f32; d];
        quant::matvec_with_emu(di.ggml_type, w, ffn, d, x, &mut a, true);
        a.iter_mut().for_each(|v| *v *= sc[e]);
        let mut folded = w.to_vec();
        for blk in folded.chunks_exact_mut(18) {
            let dv = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * sc[e];
            blk[0..2].copy_from_slice(&f32_to_f16(dv).to_le_bytes());
        }
        let mut bb = vec![0.0f32; d];
        quant::matvec_with_emu(di.ggml_type, &folded, ffn, d, x, &mut bb, true);
        println!("  expert {e:3}: A(post-scale) rel={:.2e}  B(f16-folded) rel={:.2e}", rel(&a, r), rel(&bb, r));
    }
}

/// SiTU isolation: our activation on llama.cpp's exact `ffn_moe_gate_up-{il}` vs its `ffn_moe_situ-{il}`.
#[allow(dead_code)]
pub fn situ_variants(dir: &Path, il: usize) {
    let gu = read_ref(&dir.join(format!("ffn_moe_gate_up-{il}.bin")));
    let rs = read_ref(&dir.join(format!("ffn_moe_situ-{il}.bin")));
    let (f, b, lb) = (1152usize, 4.0f32, 25.0f32);
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let variants: [(&str, Box<dyn Fn(f32, f32) -> f32>); 2] = [
        ("divide (ours)", Box::new(move |g: f32, u: f32| b * (g / b).tanh() * sig(g) * (lb * (u / lb).tanh()))),
        ("mul-by-recip, graph order", Box::new(move |g: f32, u: f32| {
            let ga = (b * (g * (1.0 / b)).tanh()) * sig(g);
            let ua = lb * (u * (1.0 / lb)).tanh();
            ga * ua
        })),
    ];
    for (name, fun) in variants.iter() {
        let (mut num, mut den, mut eq) = (0.0f64, 0.0f64, 0usize);
        for e in 0..8 {
            for i in 0..f {
                let o = fun(gu[e * 2 * f + i], gu[e * 2 * f + f + i]);
                let r = rs[e * f + i];
                num += ((o - r) as f64).powi(2);
                den += (r as f64).powi(2);
                eq += (o == r) as usize;
            }
        }
        println!("{name:28}: rel={:.2e} bit-exact={:.4}", (num / den).sqrt(), eq as f64 / (8 * f) as f64);
    }
}
