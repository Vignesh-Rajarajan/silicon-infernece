//! Whole-model GPU time of one decode step against one `T`-token batch, to find the acceptance
//! speculative decoding needs to break even.
//!
//! `cargo run --release --example verify_bench <target.gguf> <draft.gguf>`

use silicon_infer::gguf::GgufFile;
use silicon_infer::metal::AnyMetalModel;
use silicon_infer::mmap::MmapFile;
use silicon_infer::model::ModelConfig;

fn main() {
    for path in std::env::args().skip(1) {
        let path = std::path::PathBuf::from(path);
        let gguf = GgufFile::open(&path, true).expect("open GGUF");
        let cfg = ModelConfig::from_gguf(&gguf).expect("config");
        let mmap = MmapFile::open(&path).expect("mmap");
        let model = AnyMetalModel::load(cfg, &gguf, &mmap).expect("Metal model");
        let mut state = model.new_state_with_max_ctx(1024).expect("state");
        // Any valid ids do: only the time matters.
        let ids: Vec<u32> = (0..16).map(|i| 1000 + i * 37).collect();
        model.prefill(&ids, &mut state); // wires the weights

        println!("== {}", path.file_name().unwrap().to_string_lossy());
        // Wall time of the call speculative verification makes: the LM head runs on every row.
        let AnyMetalModel::Qwen35(q) = &model else { panic!("qwen35 only") };
        let mut journal = q.new_journal().expect("journal");
        let mut qs = q.new_state_with_max_ctx(1024).expect("state");
        q.prefill(&ids, &mut qs);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let step = median((0..5).map(|_| model.forward_token(ids[0], &mut state, true).1.wall_ms).collect());
        println!("T= 1  {step:>8.1} ms (plain step, median of 5)");
        for t in [2usize, 3, 4, 5, 7, 8, 9, 16] {
            let ms = median(
                (0..5)
                    .map(|_| {
                        q.checkpoint(&qs, &mut journal);
                        let started = std::time::Instant::now();
                        q.forward_journaled(&ids[..t], &mut qs, &mut journal);
                        let ms = started.elapsed().as_secs_f64() * 1000.0;
                        q.rollback(&mut qs, &mut journal, 0);
                        ms
                    })
                    .collect(),
            );
            println!("T={t:>2}  {ms:>8.1} ms = {:.2} steps", ms / step);
        }

        // A batch must give the same last-token logits as one step at a time.
        for t in [2usize, 3, 4, 8] {
            state.reset();
            let batch = model.prefill(&ids[..t], &mut state).0;
            state.reset();
            let mut step = Vec::new();
            for &id in &ids[..t] {
                step = model.forward_token(id, &mut state, true).0;
            }
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>();
            let cos = dot(&batch, &step) / (dot(&batch, &batch) * dot(&step, &step)).sqrt();
            let top = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
            println!("T={t:>2}  batch vs step: cos={cos:.6} top token {} / {}", top(&batch), top(&step));
        }
    }
}
