#[path = "../src/gguf.rs"] mod gguf;
use std::collections::BTreeMap;
fn main() {
    let p = std::env::args().nth(1).unwrap_or("/Users/vignesh/Desktop/infer-engine/inkling-gguf/Inkling-2-Mini-UD-IQ1_S.gguf".into());
    let g = gguf::GgufFile::open(&p, false).unwrap();
    let mut by: BTreeMap<(&str, String), (usize, u64)> = BTreeMap::new();
    for t in g.tensors.iter() {
        let kind = t.name.split('.').filter(|s| s.parse::<u32>().is_err()).collect::<Vec<_>>().join(".");
        let e = by.entry((t.ggml_type.name(), kind)).or_default(); e.0 += 1; e.1 += t.byte_size;
    }
    for ((ty, k), (n, b)) in by { println!("{:>8} {:>4}x {:>9.1} MB  {}", ty, n, b as f64/1e6, k); }
}
