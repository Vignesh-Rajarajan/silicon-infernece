//! Gemma 4 E2B Core AI text (+ optional vision) engine for `.litertlm` bundles.

use std::fs;
use std::io::{self, Write};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::chat::{ChatMessage, ChatStreamFormatter, ChatTemplate, StopCriteria};
use crate::generation::{
    generate, DecodeParams, FinishReason, Forward, StopCheck, StopText,
};
use crate::repl::ReplInput;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

use super::coreai::{CoreAiModel, DecodeInputs, DecodeOutputs, PrefillInputs, PrefillOutputs};
use super::interp::{Data, Interpreter, Value};
use super::proto::{parse_add_dummy_prefix, parse_llm_metadata, parse_sentencepiece, LlmMetadata};
use super::tflite::TfLiteModel;
use super::vision::{
    expand_image_placeholders, load_rgb, RgbImage, VisionEngine, VisionOutputs,
};
use super::{extract_lcai, Blob, LiteRtLmFile, SectionType};

const PREFILL: usize = 128;
const HIDDEN: usize = 1536;
const VOCAB: usize = 262144;
const LOCAL_LAYERS: usize = 12;
const GLOBAL_LAYERS: usize = 3;
const LOCAL_WIN: usize = 544;
const GLOBAL_WIN: usize = 4096;
const LOCAL_HD: usize = 256;
const GLOBAL_HD: usize = 512;

const K0: usize = LOCAL_LAYERS * LOCAL_WIN * LOCAL_HD;
const K1: usize = GLOBAL_LAYERS * GLOBAL_WIN * GLOBAL_HD;
const V0: usize = LOCAL_LAYERS * LOCAL_HD * LOCAL_WIN;
const V1: usize = GLOBAL_LAYERS * GLOBAL_HD * GLOBAL_WIN;

pub struct Gemma4Engine {
    /// Shared so the decode loop can read it while the engine is mutably borrowed.
    pub tokenizer: Arc<Tokenizer>,
    pub metadata: LlmMetadata,
    pub template: Option<ChatTemplate>,
    embedder: TfLiteModel,
    embedder_bytes: Blob,
    ple: TfLiteModel,
    ple_bytes: Blob,
    aux: TfLiteModel,
    aux_bytes: Blob,
    coreai: CoreAiModel,
    vision: Option<VisionEngine>,
    time_step: i32,
    image: Option<PromptImage>,
}

struct PromptImage {
    outputs: VisionOutputs,
    /// Next soft token to splice in; `reset` rewinds it for each generation.
    next_soft: usize,
}

impl Gemma4Engine {
    pub fn load(path: &Path) -> io::Result<Self> {
        let t0 = Instant::now();
        let file = LiteRtLmFile::open(path).map_err(|e| {
            io::Error::new(e.kind(), format!("LITERTLM open failed: {e}"))
        })?;
        let meta_sec = file
            .section_by_type(SectionType::LlmMetadataProto)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing LlmMetadataProto"))?;
        let metadata = parse_llm_metadata(meta_sec.bytes(file.bytes())?).map_err(|e| {
            io::Error::new(e.kind(), format!("LlmMetadata parse failed: {e}"))
        })?;
        let tok_sec = file
            .section_by_type(SectionType::SpTokenizer)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing SentencePiece tokenizer"))?;
        let tok_bytes = tok_sec.bytes(file.bytes())?;
        let pieces = parse_sentencepiece(tok_bytes).map_err(|e| {
            io::Error::new(e.kind(), format!("SentencePiece parse failed: {e}"))
        })?;
        let mut tokenizer = Tokenizer::from_sentencepiece(
            &pieces,
            metadata.start_token_id.unwrap_or(2) as u32,
            metadata.stop_token_ids.first().copied().unwrap_or(1) as u32,
        )?;
        tokenizer.add_dummy_prefix = parse_add_dummy_prefix(tok_bytes)?;
        let mut template = if metadata.jinja_template.is_empty() {
            None
        } else {
            let mut t = ChatTemplate::from_source(&metadata.jinja_template).map_err(|e| {
                io::Error::new(e.kind(), format!("chat template compile failed: {e}"))
            })?;
            t.set_tokens("<bos>", "<eos>");
            t.set_enable_thinking(true);
            Some(t)
        };
        let _ = &mut template;

        let embedder_bytes = file.section_blob("tf_lite_embedder")?;
        let ple_bytes = file.section_blob("tf_lite_per_layer_embedder")?;
        let aux_bytes = file.section_blob("tf_lite_aux")?;
        let embedder = TfLiteModel::parse(&embedder_bytes).map_err(|e| {
            io::Error::new(e.kind(), format!("embedder TFLite parse failed: {e}"))
        })?;
        let ple = TfLiteModel::parse(&ple_bytes)
            .map_err(|e| io::Error::new(e.kind(), format!("PLE TFLite parse failed: {e}")))?;
        let aux = TfLiteModel::parse(&aux_bytes)
            .map_err(|e| io::Error::new(e.kind(), format!("aux TFLite parse failed: {e}")))?;
        let decode_sec = file
            .section_by_model_type("tf_lite_prefill_decode")
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing prefill_decode"))?;
        // Without a digest there is nothing to trust an earlier extraction by.
        let cache = match decode_sec.items.get("sha256") {
            Some(sha) => AimodelCache::probe(aimodel_dir(sha)),
            None => AimodelCache::Missing(aimodel_dir("gemma4")),
        };
        let aimodel = match cache {
            AimodelCache::Ready(dir) => dir,
            AimodelCache::Missing(dir) => {
                let lcai = extract_lcai(decode_sec.bytes(file.bytes())?).map_err(|e| {
                    io::Error::new(e.kind(), format!("LCAI extract failed: {e}"))
                })?;
                materialize_aimodel(&dir, &lcai.files)?;
                dir
            }
        };
        eprintln!(
            "Parsed .litertlm in {:.1} ms; loading Core AI decoder (first compile can take ~30s)...",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        let coreai = CoreAiModel::load(&aimodel)?;
        let vision = file.section_by_model_type("tf_lite_vision_encoder").and_then(|_| {
            VisionEngine::from_file(&file)
                .map_err(|e| eprintln!("warning: vision disabled, failed to load the vision encoder: {e}"))
                .ok()
        });

        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            metadata,
            template,
            embedder,
            embedder_bytes,
            ple,
            ple_bytes,
            aux,
            aux_bytes,
            coreai,
            vision,
            time_step: 0,
            image: None,
        })
    }

    pub fn set_enable_thinking(&mut self, enable: bool) {
        if let Some(t) = self.template.as_mut() {
            t.set_enable_thinking(enable);
        }
    }

    pub fn set_image_path(&mut self, path: &Path) -> io::Result<usize> {
        self.set_image(&load_rgb(path)?)
    }

    /// Encode `img` for the next prompts; returns its soft-token count.
    pub fn set_image(&mut self, img: &RgbImage) -> io::Result<usize> {
        let vision = self.vision.as_ref().ok_or_else(|| {
            io::Error::new(io::ErrorKind::Unsupported, "this bundle has no vision encoder")
        })?;
        let outputs = vision.encode_rgb(img, 280)?;
        let n = outputs.n_soft;
        self.image = Some(PromptImage {
            outputs,
            next_soft: 0,
        });
        Ok(n)
    }

    pub fn clear_image(&mut self) {
        self.image = None;
    }

    pub fn reset(&mut self) {
        for cache in self.coreai.kv_caches() {
            cache.fill(0);
        }
        self.time_step = 0;
        if let Some(img) = &mut self.image {
            img.next_soft = 0;
        }
    }

    pub fn encode_prompt(&self, prompt: &str, chat: bool) -> Vec<u32> {
        let mut text = prompt.to_string();
        if let Some(img) = &self.image {
            text = expand_image_placeholders(&text, img.outputs.n_soft);
        }
        let mut ids = self.tokenizer.encode(&text);
        if !chat {
            if let Some(bos) = self.tokenizer.bos_token_id {
                if ids.first().copied() != Some(bos) {
                    ids.insert(0, bos);
                }
            }
        }
        ids
    }

    /// Generate up to `max_tokens`. `on_token` sees every generated token except the stop
    /// token, and returns `false` to end generation early.
    pub fn generate<F: FnMut(u32, &str) -> bool>(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        sampler: &mut Sampler,
        stop: &StopCriteria,
        mut on_token: F,
    ) -> io::Result<GenStats> {
        self.reset();
        if prompt_ids.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "empty prompt"));
        }
        if prompt_ids.len() >= GLOBAL_WIN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("prompt is {} tokens; the context holds {GLOBAL_WIN}", prompt_ids.len()),
            ));
        }
        let t_prefill = Instant::now();
        let mut logits = vec![0.0f32; VOCAB];
        if prompt_ids.len() > 1 {
            self.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
        }
        self.decode_token(*prompt_ids.last().unwrap(), &mut logits)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let mut history = prompt_ids.to_vec();
        let mut steps = Vec::new();
        let tok = Arc::clone(&self.tokenizer);
        let params = DecodeParams {
            sampler,
            stop,
            max_tokens,
            stop_check: StopCheck::AfterEmit,
            stop_text: StopText::Redecode,
        };
        let run = generate(
            params,
            &mut logits,
            &mut history,
            |ids| tok.decode(ids),
            |next, logits| {
                if self.time_step as usize >= GLOBAL_WIN {
                    return Ok::<_, io::Error>(Forward::ContextFull);
                }
                steps.push(self.decode_token(next, logits)?);
                Ok(Forward::Done)
            },
            |id, piece| {
                if on_token(id, piece) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            },
        )?;
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = run
            .first_sample
            .map_or(0.0, |t| t.duration_since(t_prefill).as_secs_f64() * 1000.0);
        Ok(GenStats {
            prompt_tokens: prompt_ids.len(),
            generated_tokens: run.ids.len(),
            decode_forward_steps: steps.len(),
            prefill_ms,
            ttft_ms,
            decode_ms,
            steps,
            finish: run.finish,
        })
    }

    fn prefill(&mut self, tokens: &[u32]) -> io::Result<()> {
        let mut offset = 0;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(PREFILL);
            let mut chunk = vec![0i32; PREFILL];
            let mut valid = vec![false; PREFILL];
            for i in 0..take {
                chunk[i] = tokens[offset + i] as i32;
                valid[i] = true;
            }
            self.prefill_chunk(&chunk, &valid, take)?;
            offset += take;
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, tokens: &[i32], valid: &[bool], n_valid: usize) -> io::Result<()> {
        let ids = Value {
            shape: vec![1, PREFILL],
            data: Data::I32(tokens.to_vec()),
        };
        let embedder = Interpreter::new(&self.embedder, &self.embedder_bytes);
        let emb = first_f32(embedder.run_signature("prefill_embedder_128", vec![ids.clone()]).map_err(|e| {
            io::Error::new(e.kind(), format!("prefill_embedder_128: {e}"))
        })?)?;
        let ple = Interpreter::new(&self.ple, &self.ple_bytes);
        let ple_v = first_f32(ple.run_signature("prefill_per_layer_embedder_128", vec![self.ple_ids(tokens)])?)?;
        let mut embeddings = emb;
        self.splice_vision(tokens, &mut embeddings, PREFILL);

        let mut pos = vec![0i32; PREFILL];
        for i in 0..PREFILL {
            pos[i] = self.time_step + i as i32;
        }
        let aux = Interpreter::new(&self.aux, &self.aux_bytes);
        let rope = aux.run_signature(
            "prefill_rope_128",
            vec![Value {
                shape: vec![PREFILL],
                data: Data::I32(pos.clone()),
            }],
        )?;
        let masks = aux.run_signature(
            "prefill_mask_128",
            vec![
                ids,
                Value {
                    shape: vec![],
                    data: Data::I32(vec![self.time_step]),
                },
                Value {
                    shape: vec![1, PREFILL],
                    data: Data::Bool(valid.to_vec()),
                },
            ],
        )?;
        let pos_cos = named_f32(&rope, "pos_emb_cos")?;
        let pos_sin = named_f32(&rope, "pos_emb_sin")?;
        let pos_local_cos = named_f32(&rope, "pos_emb_local_cos")?;
        let pos_local_sin = named_f32(&rope, "pos_emb_local_sin")?;
        let mask_global = named_f32(&masks, "mask_global")?;
        let mask_local = named_f32(&masks, "mask_local")?;

        let mut out_k0 = vec![0u16; LOCAL_LAYERS * PREFILL * LOCAL_HD];
        let mut out_k1 = vec![0u16; GLOBAL_LAYERS * PREFILL * GLOBAL_HD];
        let mut out_v0 = vec![0u16; LOCAL_LAYERS * LOCAL_HD * PREFILL];
        let mut out_v1 = vec![0u16; GLOBAL_LAYERS * GLOBAL_HD * PREFILL];
        self.coreai.prefill_128(
            &PrefillInputs {
                embeddings: &embeddings,
                mask_global: &mask_global,
                mask_local: &mask_local,
                ple: &ple_v,
                pos_cos: &pos_cos,
                pos_local_cos: &pos_local_cos,
                pos_local_sin: &pos_local_sin,
                pos_sin: &pos_sin,
            },
            &mut PrefillOutputs {
                k0: &mut out_k0,
                k1: &mut out_k1,
                v0: &mut out_v0,
                v1: &mut out_v1,
            },
        )?;
        write_kv_cache(
            self.coreai.kv_caches(),
            [&out_k0, &out_k1, &out_v0, &out_v1],
            &pos,
            valid,
        )?;
        self.time_step += n_valid as i32;
        Ok(())
    }

    fn decode_token(&mut self, token: u32, logits: &mut [f32]) -> io::Result<StepTiming> {
        let t_front = Instant::now();
        let ids = Value {
            shape: vec![1, 1],
            data: Data::I32(vec![token as i32]),
        };
        let embedder = Interpreter::new(&self.embedder, &self.embedder_bytes);
        let mut embeddings = first_f32(embedder.run_signature("decode_embedder", vec![ids.clone()])?)?;
        self.splice_vision(&[token as i32], &mut embeddings, 1);
        let ple = Interpreter::new(&self.ple, &self.ple_bytes);
        let ple_v = first_f32(ple.run_signature("decode_per_layer_embedder", vec![self.ple_ids(&[token as i32])])?)?;
        let aux = Interpreter::new(&self.aux, &self.aux_bytes);
        let rope = aux.run_signature(
            "decode_rope",
            vec![Value {
                shape: vec![1],
                data: Data::I32(vec![self.time_step]),
            }],
        )?;
        let masks = aux.run_signature(
            "decode_mask",
            vec![
                ids,
                Value {
                    shape: vec![],
                    data: Data::I32(vec![self.time_step]),
                },
                Value {
                    shape: vec![1, 1],
                    data: Data::Bool(vec![true]),
                },
            ],
        )?;
        let pos_cos = named_f32(&rope, "pos_emb_cos")?;
        let pos_sin = named_f32(&rope, "pos_emb_sin")?;
        let pos_local_cos = named_f32(&rope, "pos_emb_local_cos")?;
        let pos_local_sin = named_f32(&rope, "pos_emb_local_sin")?;
        let mask_global = named_f32(&masks, "mask_global")?;
        let mask_local = named_f32(&masks, "mask_local")?;

        let mut out_k0 = vec![0u16; LOCAL_LAYERS * LOCAL_HD];
        let mut out_k1 = vec![0u16; GLOBAL_LAYERS * GLOBAL_HD];
        let mut out_v0 = vec![0u16; LOCAL_LAYERS * LOCAL_HD];
        let mut out_v1 = vec![0u16; GLOBAL_LAYERS * GLOBAL_HD];
        let front_ms = t_front.elapsed().as_secs_f64() * 1000.0;
        let t_model = Instant::now();
        self.coreai.decode(
            &DecodeInputs {
                embeddings: &embeddings,
                mask_global: &mask_global,
                mask_local: &mask_local,
                ple: &ple_v,
                pos_cos: &pos_cos,
                pos_local_cos: &pos_local_cos,
                pos_local_sin: &pos_local_sin,
                pos_sin: &pos_sin,
            },
            &mut DecodeOutputs {
                k0: &mut out_k0,
                k1: &mut out_k1,
                v0: &mut out_v0,
                v1: &mut out_v1,
                logits,
            },
        )?;
        let coreai_ms = t_model.elapsed().as_secs_f64() * 1000.0;
        let t_kv = Instant::now();
        write_kv_cache(
            self.coreai.kv_caches(),
            [&out_k0, &out_k1, &out_v0, &out_v1],
            &[self.time_step],
            &[true],
        )?;
        self.time_step += 1;
        Ok(StepTiming {
            front_ms,
            coreai_ms,
            kv_ms: t_kv.elapsed().as_secs_f64() * 1000.0,
        })
    }

    /// Per-layer embeddings have no entry for image content: soft-token positions look up the
    /// `<pad>` id instead of `<|image|>`, as in the reference Gemma implementation.
    fn ple_ids(&self, tokens: &[i32]) -> Value {
        let image_id = self.tokenizer.token_id("<|image|>").unwrap_or(258880) as i32;
        let pad = self.tokenizer.token_id("<pad>").unwrap_or(0) as i32;
        let ids = tokens.iter().map(|&t| if t == image_id { pad } else { t }).collect();
        Value {
            shape: vec![1, tokens.len()],
            data: Data::I32(ids),
        }
    }

    fn splice_vision(&mut self, tokens: &[i32], embeddings: &mut [f32], t: usize) {
        let Some(img) = &mut self.image else { return };
        let image_id = self.tokenizer.token_id("<|image|>").unwrap_or(258880) as i32;
        let eoi_id = self.tokenizer.token_id("<image|>").unwrap_or(258882) as i32;
        let _ = t;
        for (i, &tok) in tokens.iter().enumerate() {
            if tok == image_id && img.next_soft < img.outputs.n_soft {
                let soft_i = img.next_soft;
                let src = &img.outputs.embeddings[soft_i * HIDDEN..(soft_i + 1) * HIDDEN];
                embeddings[i * HIDDEN..(i + 1) * HIDDEN].copy_from_slice(src);
                img.next_soft += 1;
            } else if tok == eoi_id && img.outputs.eoi.len() >= HIDDEN {
                embeddings[i * HIDDEN..(i + 1) * HIDDEN].copy_from_slice(&img.outputs.eoi[..HIDDEN]);
            }
        }
    }
}

pub struct GenStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub decode_forward_steps: usize,
    pub prefill_ms: f64,
    /// Prefill plus sampling of the first token.
    pub ttft_ms: f64,
    pub decode_ms: f64,
    /// One entry per decode step after prefill.
    pub steps: Vec<StepTiming>,
    pub finish: FinishReason,
}

impl GenStats {
    /// Decode throughput; the first token comes from prefill, so only forward steps count.
    pub fn decode_tok_s(&self) -> f64 {
        if self.decode_ms > 0.0 {
            self.decode_forward_steps as f64 / (self.decode_ms / 1000.0)
        } else {
            0.0
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepTiming {
    /// Embedder, per-layer embeddings, RoPE and masks.
    pub front_ms: f64,
    pub coreai_ms: f64,
    pub kv_ms: f64,
}

/// The extracted `.aimodel` directory of a bundle.
enum AimodelCache {
    Ready(PathBuf),
    /// Absent or incomplete: extract into it.
    Missing(PathBuf),
}

impl AimodelCache {
    /// Files are renamed into place only once fully written, so presence means complete.
    fn probe(dir: PathBuf) -> Self {
        let complete = ["main.hash", "main.mlirb", "metadata.json"]
            .iter()
            .all(|f| fs::metadata(dir.join(f)).map_or(false, |m| m.len() > 0));
        if complete {
            Self::Ready(dir)
        } else {
            Self::Missing(dir)
        }
    }
}

fn materialize_aimodel(dir: &Path, files: &[(String, Vec<u8>)]) -> io::Result<()> {
    fs::create_dir_all(dir)?;
    for (name, data) in files {
        let path = dir.join(name);
        let tmp = dir.join(format!("{name}.tmp"));
        fs::write(&tmp, data)?;
        fs::rename(&tmp, &path)?;
    }
    Ok(())
}

fn aimodel_dir(sha: &str) -> PathBuf {
    dirs_cache().join(format!("{sha}.aimodel"))
}

fn dirs_cache() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join("Library/Caches/silicon-infer/coreai")
    } else {
        std::env::temp_dir().join("silicon-infer-coreai")
    }
}

fn first_f32(outs: Vec<(String, Value)>) -> io::Result<Vec<f32>> {
    outs.into_iter()
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty TFLite output"))?
        .1
        .f32s()
}

fn named_f32(outs: &[(String, Value)], name: &str) -> io::Result<Vec<f32>> {
    outs.iter()
        .find(|(n, _)| n == name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing output {name}")))?
        .1
        .f32s()
}

/// Write the K/V slices of `T = valid.len()` new tokens into the KV caches, in place; token
/// `i` sits at position `pos[i]`. This is what the bundle's `*_cache_update` graphs compute for
/// every chunk the engine issues (they would shift a global chunk starting past `4096 - T`).
///
/// `caches` and `slices` are both `[k_local, k_global, v_local, v_global]`. K is
/// `[layers, 1, slots, dim]` and V is `[layers, 1, dim, slots]`, with `T` slots in a slice.
/// The local cache is a ring of 544 slots; the global one holds every position. Invalid
/// tokens leave the caches untouched, and nothing is written if any argument is rejected.
pub fn write_kv_cache(
    caches: [&mut [u16]; 4],
    slices: [&[u16]; 4],
    pos: &[i32],
    valid: &[bool],
) -> io::Result<()> {
    let t = valid.len();
    let bad = |msg: String| io::Error::new(io::ErrorKind::InvalidInput, msg);
    let [k0, k1, v0, v1] = caches;
    let [sk0, sk1, sv0, sv1] = slices;
    let lens = [k0.len(), k1.len(), v0.len(), v1.len()];
    let slice_lens = [sk0.len(), sk1.len(), sv0.len(), sv1.len()];
    let per_token = [K0 / LOCAL_WIN, K1 / GLOBAL_WIN, V0 / LOCAL_WIN, V1 / GLOBAL_WIN];
    if pos.len() != t || lens != [K0, K1, V0, V1] || slice_lens != per_token.map(|n| n * t) {
        return Err(bad("KV cache update: tensor size mismatch".into()));
    }
    for (&p, _) in pos.iter().zip(valid).filter(|(_, &ok)| ok) {
        if !(0..GLOBAL_WIN as i32).contains(&p) {
            return Err(bad(format!("KV cache update: position {p} is outside 0..{GLOBAL_WIN}")));
        }
    }
    for (i, (&p, _)) in pos.iter().zip(valid).enumerate().filter(|(_, (_, &ok))| ok) {
        let p = p as usize;
        write_k(k0, sk0, LOCAL_HD, LOCAL_WIN, p % LOCAL_WIN, t, i);
        write_k(k1, sk1, GLOBAL_HD, GLOBAL_WIN, p, t, i);
        write_v(v0, sv0, LOCAL_WIN, p % LOCAL_WIN, t, i);
        write_v(v1, sv1, GLOBAL_WIN, p, t, i);
    }
    Ok(())
}

/// Copy row `i` of each layer's `[t, dim]` slice to row `slot` of its `[slots, dim]` cache.
fn write_k(cache: &mut [u16], slice: &[u16], dim: usize, slots: usize, slot: usize, t: usize, i: usize) {
    for (layer, src) in cache.chunks_exact_mut(slots * dim).zip(slice.chunks_exact(t * dim)) {
        layer[slot * dim..][..dim].copy_from_slice(&src[i * dim..][..dim]);
    }
}

/// Copy column `i` of each `[dim, t]` slice to column `slot` of its `[dim, slots]` cache. The
/// layer and `dim` axes are contiguous in both, so one walk over rows covers them.
fn write_v(cache: &mut [u16], slice: &[u16], slots: usize, slot: usize, t: usize, i: usize) {
    for (row, src) in cache.chunks_exact_mut(slots).zip(slice.chunks_exact(t)) {
        row[slot] = src[i];
    }
}

/// CLI entry for `.litertlm` models. Leaves the GGUF path untouched.
pub fn run_cli(
    model_path: &Path,
    prompt: &str,
    system_prompt: Option<&str>,
    chat: bool,
    repl: bool,
    serve: bool,
    hide_thinking: bool,
    raw_tags: bool,
    greedy: bool,
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rep_penalty: f32,
    seed: u64,
    stop_strings: Vec<String>,
    image: Option<&Path>,
    host: &str,
    port: u16,
    bench: bool,
) -> io::Result<()> {
    let t0 = Instant::now();
    let mut engine = Gemma4Engine::load(model_path)?;
    engine.set_enable_thinking(!hide_thinking);
    if let Some(img) = image {
        let n = engine.set_image_path(img)?;
        eprintln!("Encoded image into {n} vision soft tokens");
    }
    eprintln!(
        "Loaded Gemma 4 E2B Core AI bundle in {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    if serve {
        return run_server(&mut engine, host, port, max_tokens, greedy, temp, top_k, top_p, min_p, rep_penalty, seed);
    }

    let mut sampler = if greedy {
        let mut s = Sampler::greedy();
        s.rep_penalty = rep_penalty;
        s
    } else {
        Sampler::new(temp, top_k, top_p, min_p, rep_penalty, seed)
    };
    let mut stop = StopCriteria::default_for_tokenizer(&engine.tokenizer, stop_strings.clone());
    for id in &engine.metadata.stop_token_ids {
        let id = *id as u32;
        if !stop.stop_token_ids.contains(&id) {
            stop.stop_token_ids.push(id);
        }
    }
    if let Some(id) = engine.tokenizer.token_id("<turn|>") {
        if !stop.stop_token_ids.contains(&id) {
            stop.stop_token_ids.push(id);
        }
    }

    // With a template, the REPL keeps the conversation and re-renders all of it each turn.
    let templated = chat && engine.template.is_some();
    let render = |engine: &Gemma4Engine, history: &[ChatMessage]| -> io::Result<String> {
        match engine.template.as_ref() {
            Some(t) if chat => t.render(history, None),
            _ => Ok(history.last().map(|m| m.content.clone()).unwrap_or_default()),
        }
    };
    let system: Vec<ChatMessage> = system_prompt.map(ChatMessage::system).into_iter().collect();
    let user_message = |history: &[ChatMessage], text: &str| -> ChatMessage {
        let first = history.iter().all(|m| m.role != "user");
        if templated && image.is_some() && first && !text.contains("<|image|>") {
            ChatMessage::user(format!("<|image|>\n{text}"))
        } else {
            ChatMessage::user(text)
        }
    };

    if repl {
        let stdin = io::stdin();
        let mut hide_thinking = hide_thinking;
        let mut history = system.clone();
        loop {
            eprint!("user> ");
            let _ = io::stderr().flush();
            let mut line = String::new();
            if stdin.read_line(&mut line)? == 0 {
                break;
            }
            let line = line.trim();
            // Apart from `/effort`, commands here are whole lines: `/exit now` is unknown.
            let bare = !line.contains(char::is_whitespace);
            let line = match ReplInput::parse(line) {
                ReplInput::Empty => continue,
                ReplInput::Exit if bare => break,
                ReplInput::Clear if bare => {
                    history = system.clone();
                    eprintln!("Conversation cleared.");
                    continue;
                }
                ReplInput::ToggleThinking if bare => {
                    hide_thinking = !hide_thinking;
                    engine.set_enable_thinking(!hide_thinking);
                    eprintln!("Thinking {}.", if hide_thinking { "off" } else { "on" });
                    continue;
                }
                ReplInput::Effort(_) => {
                    eprintln!("This model has no effort setting.");
                    continue;
                }
                ReplInput::Message(text) => text,
                _ => {
                    eprintln!("Unknown command {line} (/clear, /reset, /thinking, /exit, /quit)");
                    continue;
                }
            };
            if !templated {
                history.clear();
            }
            history.push(user_message(&history, line));
            let ids = engine.encode_prompt(&render(&engine, &history)?, chat);
            let mut formatter = ChatStreamFormatter::new(hide_thinking, raw_tags);
            let mut stdout = io::stdout();
            let mut generated = Vec::new();
            let result = engine.generate(&ids, max_tokens, &mut sampler, &stop, |id, piece| {
                generated.push(id);
                formatter.push(piece, &mut stdout).is_ok()
            });
            match result {
                Ok(stats) => {
                    let _ = formatter.finish(&mut stdout);
                    if stats.finish == FinishReason::Length {
                        eprintln!("[reply cut off at {max_tokens} tokens; raise --max-tokens]");
                    }
                    let answer = answer_text(&engine.tokenizer.decode(&generated));
                    history.push(ChatMessage::assistant(answer));
                }
                Err(e) if e.kind() == io::ErrorKind::InvalidInput => {
                    history.pop();
                    eprintln!("error: {e}. Message dropped; /clear starts a new conversation.");
                }
                Err(e) => return Err(e),
            }
        }
        return Ok(());
    }

    let mut messages = system.clone();
    messages.push(user_message(&messages, prompt));
    let ids = engine.encode_prompt(&render(&engine, &messages)?, chat);
    if !chat && !bench {
        print!("{prompt}");
        let _ = io::stdout().flush();
    }
    let mut formatter = ChatStreamFormatter::new(hide_thinking, raw_tags);
    let mut stdout = io::stdout();
    let mut generated = Vec::new();
    let stats = engine.generate(&ids, max_tokens, &mut sampler, &stop, |id, piece| {
        generated.push(id);
        if bench {
            true
        } else if chat {
            formatter.push(piece, &mut stdout).is_ok()
        } else {
            write!(stdout, "{piece}").and_then(|_| stdout.flush()).is_ok()
        }
    })?;
    if bench {
        println!("{}", engine.tokenizer.decode(&generated));
        print_bench(&stats);
        return Ok(());
    }
    if chat {
        let _ = formatter.finish(&mut stdout);
    } else {
        println!();
    }
    eprintln!(
        "\n[timings] prefill: {} tok in {:.1} ms | decode: {} tok ({} fwd) in {:.1} ms ({:.2} tok/s)",
        stats.prompt_tokens,
        stats.prefill_ms,
        stats.generated_tokens,
        stats.decode_forward_steps,
        stats.decode_ms,
        stats.decode_tok_s()
    );
    Ok(())
}

/// The assistant's answer alone: reasoning channels and channel tags removed, as the chat
/// template's `strip_thinking` does.
fn answer_text(generated: &str) -> String {
    let answer: String = generated
        .split("<channel|>")
        .map(|part| part.split("<|channel>").next().unwrap_or(""))
        .collect();
    answer.trim().to_string()
}

fn print_bench(stats: &GenStats) {
    let prefill_tok_s = if stats.prefill_ms > 0.0 {
        stats.prompt_tokens as f64 / (stats.prefill_ms / 1000.0)
    } else {
        0.0
    };
    eprintln!(
        "\n[bench] prefill: {} tok in {:.1} ms ({prefill_tok_s:.1} tok/s) | TTFT {:.1} ms",
        stats.prompt_tokens, stats.prefill_ms, stats.ttft_ms
    );
    eprintln!(
        "[bench] decode: {} tok ({} fwd) in {:.1} ms ({:.2} tok/s)",
        stats.generated_tokens,
        stats.decode_forward_steps,
        stats.decode_ms,
        stats.decode_tok_s()
    );
    let n = stats.steps.len();
    if n == 0 {
        return;
    }
    let mut totals: Vec<f64> = stats.steps.iter().map(|s| s.front_ms + s.coreai_ms + s.kv_ms).collect();
    totals.sort_by(f64::total_cmp);
    let pct = |p: f64| totals[((n - 1) as f64 * p).round() as usize];
    let mean = |f: fn(&StepTiming) -> f64| stats.steps.iter().map(f).sum::<f64>() / n as f64;
    eprintln!("[bench] per decode step: p50 {:.2} ms | p95 {:.2} ms", pct(0.50), pct(0.95));
    eprintln!(
        "[bench] mean per step: front-end (embedder+PLE+RoPE+masks) {:.2} ms | Core AI {:.2} ms | KV update {:.2} ms",
        mean(|s| s.front_ms),
        mean(|s| s.coreai_ms),
        mean(|s| s.kv_ms)
    );
}

fn run_server(
    engine: &mut Gemma4Engine,
    host: &str,
    port: u16,
    default_max_tokens: usize,
    greedy: bool,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    rep_penalty: f32,
    seed: u64,
) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        crate::server::run_litertlm_server(
            engine,
            host,
            port,
            default_max_tokens,
            greedy,
            temp,
            top_k,
            top_p,
            min_p,
            rep_penalty,
            seed,
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (
            engine,
            host,
            port,
            default_max_tokens,
            greedy,
            temp,
            top_k,
            top_p,
            min_p,
            rep_penalty,
            seed,
        );
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "--serve for .litertlm currently requires macOS",
        ))
    }
}
