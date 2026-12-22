//! Gemma 4 vision preprocess + TFLite encoder/adapter/EOI.

use std::io;
use std::path::Path;

use rayon::prelude::*;

use super::interp::{Data, Interpreter, Value};
use super::tflite::TfLiteModel;
use super::{Blob, LiteRtLmFile};

const PATCH: usize = 16;
const POOL: usize = 3;
const SIDE_MULT: usize = PATCH * POOL; // 48

#[derive(Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

pub struct VisionOutputs {
    pub embeddings: Vec<f32>, // [n_soft, 1536]
    pub n_soft: usize,
    pub eoi: Vec<f32>, // [1536]
}

pub struct VisionEngine {
    encoder: TfLiteModel,
    encoder_bytes: Blob,
    adapter: TfLiteModel,
    adapter_bytes: Blob,
    eoi: TfLiteModel,
    eoi_bytes: Blob,
}

impl VisionEngine {
    pub fn from_file(file: &LiteRtLmFile) -> io::Result<Self> {
        let encoder_bytes = file.section_blob("tf_lite_vision_encoder")?;
        let adapter_bytes = file.section_blob("tf_lite_vision_adapter")?;
        let eoi_bytes = file.section_blob("tf_lite_end_of_vision")?;
        Ok(Self {
            encoder: TfLiteModel::parse(&encoder_bytes)?,
            encoder_bytes,
            adapter: TfLiteModel::parse(&adapter_bytes)?,
            adapter_bytes,
            eoi: TfLiteModel::parse(&eoi_bytes)?,
            eoi_bytes,
        })
    }

    pub fn encode_path(&self, path: &Path, max_soft: usize) -> io::Result<VisionOutputs> {
        let img = load_rgb(path)?;
        self.encode_rgb(&img, max_soft)
    }

    pub fn encode_rgb(&self, img: &RgbImage, max_soft: usize) -> io::Result<VisionOutputs> {
        let budget = match max_soft {
            70 | 140 | 280 => max_soft,
            _ => 280,
        };
        eprintln!("Encoding image with vision_{budget}...");
        let patches = preprocess(img, budget)?;
        let (features, n_soft) = self.features(&patches, budget)?;
        let adapter = Interpreter::new(&self.adapter, &self.adapter_bytes);
        let adapted = adapter.run_signature(
            &format!("vision_adapter_{budget}"),
            vec![Value {
                shape: vec![1, features.len() / 768, 768],
                data: Data::f32(features),
            }],
        )?;
        let mm = adapted
            .into_iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "vision adapter produced no output"))?;
        let mm_f = mm.f32s()?;
        let embeddings = mm_f[..n_soft * 1536].to_vec();

        let eoi_interp = Interpreter::new(&self.eoi, &self.eoi_bytes);
        let eoi_out = eoi_interp.run_signature("eoi", vec![])?;
        let eoi = eoi_out
            .into_iter()
            .next()
            .map(|(_, v)| v.f32s())
            .transpose()?
            .unwrap_or_else(|| vec![0.0; 1536]);

        Ok(VisionOutputs {
            embeddings,
            n_soft,
            eoi,
        })
    }

    /// Run the encoder: 768-d features for every soft-token slot, and the valid count.
    fn features(&self, patches: &Patches, budget: usize) -> io::Result<(Vec<f32>, usize)> {
        let n_patches = budget * POOL * POOL;
        let images = Value {
            shape: vec![1, n_patches, 768],
            data: Data::f32(patches.pixels.clone()),
        };
        let positions = Value {
            shape: vec![1, n_patches, 2],
            data: Data::I32(patches.positions.clone()),
        };
        let enc = Interpreter::new(&self.encoder, &self.encoder_bytes);
        let mut features = None;
        let mut n_soft = budget;
        for (name, v) in enc.run_signature(&format!("vision_{budget}"), vec![images, positions])? {
            match name.as_str() {
                "features" => features = Some(v.f32s()?),
                "mask" => n_soft = v.bools()?.iter().filter(|b| **b).count().max(1),
                _ => {}
            }
        }
        let features = features
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "vision encoder missing features"))?;
        let n_slots = features.len() / 768;
        Ok((features, n_soft.min(n_slots).min(budget)))
    }
}

/// Encoder features `[n_soft_slots, 768]` for an image, before the adapter. Used by the
/// LiteRT parity check to separate encoder and adapter error.
pub fn encode_features(engine: &VisionEngine, img: &RgbImage, budget: usize) -> io::Result<Vec<f32>> {
    Ok(engine.features(&preprocess(img, budget)?, budget)?.0)
}

/// Encoder inputs, padded to the patch budget.
pub struct Patches {
    /// `[n_patches, 768]`, RGB in 0..1.
    pub pixels: Vec<f32>,
    /// `[n_patches, 2]` as (x, y); -1 marks padding.
    pub positions: Vec<i32>,
}

pub fn aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    max_patches: usize,
) -> (usize, usize) {
    let total_px = (height * width).max(1) as f64;
    let target_px = (max_patches * PATCH * PATCH) as f64;
    let factor = (target_px / total_px).sqrt();
    let ideal_h = factor * height as f64;
    let ideal_w = factor * width as f64;
    let mut target_h = ((ideal_h / SIDE_MULT as f64).floor() as usize) * SIDE_MULT;
    let mut target_w = ((ideal_w / SIDE_MULT as f64).floor() as usize) * SIDE_MULT;
    let max_side = (max_patches / (POOL * POOL)) * SIDE_MULT;
    if target_h == 0 && target_w == 0 {
        target_h = SIDE_MULT;
        target_w = SIDE_MULT;
    } else if target_h == 0 {
        target_h = SIDE_MULT;
        target_w = ((width / height.max(1)) * SIDE_MULT).min(max_side).max(SIDE_MULT);
    } else if target_w == 0 {
        target_w = SIDE_MULT;
        target_h = ((height / width.max(1)) * SIDE_MULT).min(max_side).max(SIDE_MULT);
    }
    (target_h.max(SIDE_MULT), target_w.max(SIDE_MULT))
}

pub fn preprocess(img: &RgbImage, budget: usize) -> io::Result<Patches> {
    let max_patches = budget * POOL * POOL;
    let (th, tw) = aspect_ratio_preserving_size(img.height, img.width, max_patches);
    let resized = resize_bicubic(img, tw, th);
    let patch_h = th / PATCH;
    let patch_w = tw / PATCH;
    let real = patch_h * patch_w;
    let mut pixels = vec![0.0f32; max_patches * 768];
    let mut positions = vec![-1i32; max_patches * 2];
    for py in 0..patch_h {
        for px in 0..patch_w {
            let idx = py * patch_w + px;
            if idx >= max_patches {
                break;
            }
            let mut k = 0;
            for iy in 0..PATCH {
                for ix in 0..PATCH {
                    let y = py * PATCH + iy;
                    let x = px * PATCH + ix;
                    let src = (y * tw + x) * 3;
                    for c in 0..3 {
                        pixels[idx * 768 + k] = resized.rgb[src + c] as f32 / 255.0;
                        k += 1;
                    }
                }
            }
            positions[idx * 2] = px as i32;
            positions[idx * 2 + 1] = py as i32;
        }
    }
    let _ = real;
    Ok(Patches { pixels, positions })
}

/// Separable bicubic resize. When shrinking, the filter widens with the scale factor so every
/// source pixel contributes (same scheme as Pillow and torchvision with `antialias=True`).
fn resize_bicubic(img: &RgbImage, tw: usize, th: usize) -> RgbImage {
    if img.width == tw && img.height == th {
        return img.clone();
    }
    let xs = filter_weights(img.width, tw);
    let ys = filter_weights(img.height, th);
    let mut mid = vec![0.0f32; img.height * tw * 3];
    mid.par_chunks_mut(tw * 3)
        .zip(img.rgb.par_chunks(img.width * 3))
        .for_each(|(dst, src)| {
            for (px, (start, w)) in dst.chunks_mut(3).zip(&xs) {
                for (k, w) in w.iter().enumerate() {
                    for c in 0..3 {
                        px[c] += w * src[(start + k) * 3 + c] as f32;
                    }
                }
            }
        });
    let mut rgb = vec![0u8; tw * th * 3];
    rgb.par_chunks_mut(tw * 3).zip(&ys).for_each(|(dst, (start, w))| {
        let mut acc = vec![0.0f32; tw * 3];
        for (k, w) in w.iter().enumerate() {
            let row = &mid[(start + k) * tw * 3..(start + k + 1) * tw * 3];
            acc.iter_mut().zip(row).for_each(|(a, x)| *a += w * x);
        }
        for (d, a) in dst.iter_mut().zip(&acc) {
            *d = a.round().clamp(0.0, 255.0) as u8;
        }
    });
    RgbImage { width: tw, height: th, rgb }
}

/// For each output pixel: first source index and normalized weights.
fn filter_weights(src: usize, dst: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = src as f64 / dst as f64;
    let widen = scale.max(1.0);
    let support = 2.0 * widen;
    (0..dst)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = (center - support + 0.5).floor().max(0.0) as usize;
            let hi = ((center + support + 0.5).floor() as usize).min(src);
            let w: Vec<f64> = (lo..hi).map(|x| cubic((x as f64 + 0.5 - center) / widen)).collect();
            let sum: f64 = w.iter().sum();
            (lo, w.into_iter().map(|w| (w / sum) as f32).collect())
        })
        .collect()
}

/// Cubic convolution kernel with a = -0.5.
fn cubic(t: f64) -> f64 {
    let t = t.abs();
    if t <= 1.0 {
        (1.5 * t - 2.5) * t * t + 1.0
    } else if t < 2.0 {
        ((-0.5 * t + 2.5) * t - 4.0) * t + 2.0
    } else {
        0.0
    }
}

#[cfg(all(target_os = "macos", silicon_coreai))]
extern "C" {
    fn silicon_load_image_rgb(
        path: *const std::os::raw::c_char,
        out_w: *mut i32,
        out_h: *mut i32,
        out_rgb: *mut *mut u8,
    ) -> i32;
    fn silicon_decode_image_rgb(
        bytes: *const u8,
        len: usize,
        out_w: *mut i32,
        out_h: *mut i32,
        out_rgb: *mut *mut u8,
    ) -> i32;
    fn silicon_free_image_rgb(ptr: *mut u8);
}

/// Decode an image file (PNG, JPEG, HEIC, ...) to RGB8.
pub fn load_rgb(path: &Path) -> io::Result<RgbImage> {
    #[cfg(all(target_os = "macos", silicon_coreai))]
    {
        let c = std::ffi::CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "image path contains NUL"))?;
        take_rgb(&path.display().to_string(), |w, h, p| unsafe {
            silicon_load_image_rgb(c.as_ptr(), w, h, p)
        })
    }
    #[cfg(not(all(target_os = "macos", silicon_coreai)))]
    {
        let _ = path;
        Err(no_image_bridge())
    }
}

/// Decode an in-memory image file to RGB8.
pub fn decode_rgb(bytes: &[u8]) -> io::Result<RgbImage> {
    #[cfg(all(target_os = "macos", silicon_coreai))]
    {
        take_rgb("from memory", |w, h, p| unsafe {
            silicon_decode_image_rgb(bytes.as_ptr(), bytes.len(), w, h, p)
        })
    }
    #[cfg(not(all(target_os = "macos", silicon_coreai)))]
    {
        let _ = bytes;
        Err(no_image_bridge())
    }
}

#[cfg(not(all(target_os = "macos", silicon_coreai)))]
fn no_image_bridge() -> io::Error {
    io::Error::new(
        io::ErrorKind::Unsupported,
        "image loading requires the macOS ImageIO bridge",
    )
}

/// Run a bridge decode call and copy its buffer into an owned image.
#[cfg(all(target_os = "macos", silicon_coreai))]
fn take_rgb(what: &str, call: impl FnOnce(*mut i32, *mut i32, *mut *mut u8) -> i32) -> io::Result<RgbImage> {
    let (mut w, mut h) = (0i32, 0i32);
    let mut ptr: *mut u8 = std::ptr::null_mut();
    let rc = call(&mut w, &mut h, &mut ptr);
    if rc != 0 || ptr.is_null() || w <= 0 || h <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("failed to decode image {what}"),
        ));
    }
    let (width, height) = (w as usize, h as usize);
    // SAFETY: on success the bridge returns `width * height * 3` initialized bytes.
    let rgb = unsafe { std::slice::from_raw_parts(ptr, width * height * 3).to_vec() };
    unsafe { silicon_free_image_rgb(ptr) };
    Ok(RgbImage { width, height, rgb })
}

pub fn expand_image_placeholders(prompt: &str, n_soft: usize) -> String {
    if !prompt.contains("<|image|>") {
        return prompt.to_string();
    }
    let mut replacement = String::from("<|image>");
    for _ in 0..n_soft {
        replacement.push_str("<|image|>");
    }
    replacement.push_str("<image|>");
    prompt.replace("<|image|>", &replacement)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_snaps_to_multiples_of_48() {
        let (h, w) = aspect_ratio_preserving_size(1080, 1920, 280 * 9);
        assert_eq!(h % 48, 0);
        assert_eq!(w % 48, 0);
        assert!(h * w <= 280 * 9 * 16 * 16);
    }

    #[test]
    fn downscaling_averages_fine_detail() {
        // A 1 px checkerboard has no detail left at 1/8 size: it must become mid gray.
        let (width, height) = (384, 384);
        let rgb = (0..width * height)
            .flat_map(|i| [if (i % width + i / width) % 2 == 0 { 255u8 } else { 0 }; 3])
            .collect();
        let out = resize_bicubic(&RgbImage { width, height, rgb }, 48, 48);
        assert!(out.rgb.iter().all(|&v| (120..=135).contains(&v)));
    }

    #[test]
    fn resizing_keeps_flat_color_and_orientation() {
        let flat = RgbImage { width: 7, height: 5, rgb: [30u8, 90, 180].repeat(35) };
        for (w, h) in [(48, 96), (3, 2)] {
            assert!(resize_bicubic(&flat, w, h).rgb.chunks(3).all(|p| p == [30, 90, 180]));
        }
        let split = RgbImage { width: 2, height: 1, rgb: vec![255, 0, 0, 0, 0, 255] };
        let out = resize_bicubic(&split, 8, 4);
        assert_eq!(&out.rgb[..3], [255, 0, 0]);
        assert_eq!(&out.rgb[21..24], [0, 0, 255]);
    }

    #[test]
    fn expands_image_placeholder() {
        let s = expand_image_placeholders("see <|image|> now", 2);
        assert_eq!(s, "see <|image><|image|><|image|><image|> now");
    }
}
