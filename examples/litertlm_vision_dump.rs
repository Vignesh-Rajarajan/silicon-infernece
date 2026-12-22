//! Dump vision encoder inputs and outputs for comparison with LiteRT.
//! Usage: `litertlm_vision_dump MODEL IMAGE OUT_DIR [70|140|280]`; see `scripts/litert_vision_parity.py`.

use std::{env, fs, path::Path};

use silicon_infer::litertlm::vision::{encode_features, load_rgb, preprocess, VisionEngine};
use silicon_infer::litertlm::LiteRtLmFile;

fn main() -> std::io::Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [model, image, out, rest @ ..] = &args[..] else {
        eprintln!("usage: litertlm_vision_dump MODEL IMAGE OUT_DIR [70|140|280]");
        std::process::exit(2);
    };
    let budget: usize = rest.first().map_or(280, |s| s.parse().expect("budget"));
    let out = Path::new(out);
    fs::create_dir_all(out)?;
    let f32s = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();

    let img = load_rgb(Path::new(image))?;
    let patches = preprocess(&img, budget)?;
    fs::write(out.join("images.f32"), f32s(&patches.pixels))?;
    let pos: Vec<u8> = patches.positions.iter().flat_map(|x| x.to_le_bytes()).collect();
    fs::write(out.join("positions.i32"), pos)?;

    let engine = VisionEngine::from_file(&LiteRtLmFile::open(model)?)?;
    // Adapter input straight from the encoder, so a mismatch can be pinned on encoder or adapter.
    let features = encode_features(&engine, &img, budget)?;
    fs::write(out.join("features.f32"), f32s(&features))?;
    let v = engine.encode_rgb(&img, budget)?;
    fs::write(out.join("embeddings.f32"), f32s(&v.embeddings))?;
    fs::write(out.join("eoi.f32"), f32s(&v.eoi))?;
    println!("{} soft tokens", v.n_soft);
    Ok(())
}
