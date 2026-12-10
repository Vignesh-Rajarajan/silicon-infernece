use std::collections::HashSet;
use std::env;
use std::process;
use std::time::Instant;

use inkling_rs::config::Inkling2Config;
use inkling_rs::gguf::{GgmlType, GgufFile};
use inkling_rs::mmap::MmapFile;
use inkling_rs::quant;
use inkling_rs::tokenizer::Tokenizer;

const DEFAULT_MODEL_PATH: &str =
    "/Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf";

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_MODEL_PATH.to_string());

    let t0 = Instant::now();
    let gguf = GgufFile::open(&path, true).unwrap_or_else(|e| {
        eprintln!("Failed to open GGUF '{path}': {e}");
        process::exit(1);
    });
    let cfg = Inkling2Config::from_gguf(&gguf).expect("Config parse failed");
    let tok = Tokenizer::from_gguf(&gguf).expect("Tokenizer load failed");
    let mmap = MmapFile::open(&path).expect("mmap failed");
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

    println!("=== inkling-rs :: Milestone 3 (All 14 Quant Types + Fused Dot Verification) ===");
    println!(
        "Loaded {} ({} tensors, {} vocab) + mmap in {:.2} ms",
        cfg.name,
        gguf.tensors.len(),
        tok.id_to_token.len(),
        load_ms
    );

    // Pick one representative tensor for every distinct quantization type in the file,
    // dequantize row 0, check finiteness, and verify fused `dot_row` matches explicit dot.
    let mut seen: HashSet<GgmlType> = HashSet::new();
    println!(
        "\n{:<10} {:<36} {:>7} {:>10} {:>10} {:>10}",
        "Type", "Sample Tensor", "RowLen", "L2 Norm", "Min/Max", "DotErr"
    );

    for info in &gguf.tensors {
        if !seen.insert(info.ggml_type) {
            continue;
        }
        let bytes = mmap.tensor_bytes(&gguf, info).expect("tensor slice failed");
        let row_len = info.dims[0] as usize;
        let mut row = vec![0.0f32; row_len];
        quant::read_row_f32(info.ggml_type, bytes, row_len, 0, &mut row);

        // Sanity check: no NaNs or Infs in real dequantized weights.
        assert!(
            row.iter().all(|v| v.is_finite()),
            "Non-finite value detected in {} ({})",
            info.name,
            info.ggml_type.name()
        );

        // Verify fused block-by-block `dot_row` matches explicit dequantize + dot.
        let x: Vec<f32> = (0..row_len)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.01)
            .collect();
        let ref_dot: f32 = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let rb = quant::row_byte_len(info.ggml_type, row_len);
        let fused_dot = quant::dot_row(info.ggml_type, &bytes[..rb], &x);
        let err = (ref_dot - fused_dot).abs();
        assert!(
            err < 1e-4,
            "dot_row mismatch for {}: ref={ref_dot} fused={fused_dot}",
            info.ggml_type.name()
        );

        let l2 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        let min = row.iter().copied().fold(f32::INFINITY, f32::min);
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        println!(
            "{:<10} {:<36} {:>7} {:>10.4} {:>4.2}/{:<4.2} {:>10.2e}",
            info.ggml_type.name(),
            info.name,
            row_len,
            l2,
            min,
            max,
            err
        );
    }

    println!(
        "\nAll {} quantization types in the model dequantized & verified cleanly!",
        seen.len()
    );
}
