//! LiteRT-LM / Gemma 4 container tests. Real-model checks run only when
//! `SILICON_INFER_LITERTLM_MODEL` is set; no hardcoded local paths.

use silicon_infer::litertlm::interp::{Data, Interpreter, Value};
use silicon_infer::litertlm::proto::parse_llm_metadata;
use silicon_infer::litertlm::tflite::{TensorType, TfLiteModel};
use silicon_infer::litertlm::{extract_lcai, parse_header, Blob, LiteRtLmFile, SectionType};

#[test]
fn rejects_truncated_header() {
    let err = parse_header(b"LITERTLM").unwrap_err();
    assert!(err.to_string().contains("LITERTLM") || err.to_string().contains("header"));
}

#[test]
fn real_model_header_when_env_set() {
    let Ok(path) = std::env::var("SILICON_INFER_LITERTLM_MODEL") else {
        eprintln!("skip: SILICON_INFER_LITERTLM_MODEL unset");
        return;
    };
    let file = LiteRtLmFile::open(&path).expect("open litertlm");
    assert!(file.sections.len() >= 12);
    assert!(file.section_by_type(SectionType::LlmMetadataProto).is_some());
    assert!(file.section_by_type(SectionType::SpTokenizer).is_some());
    assert!(file.section_by_model_type("tf_lite_embedder").is_some());
    assert!(file.section_by_model_type("tf_lite_prefill_decode").is_some());
    assert!(file.section_by_model_type("tf_lite_aux").is_some());
}

/// Runs the real encoder and adapter on a synthetic image; does not need Core AI.
#[test]
fn real_model_vision_when_env_set() {
    use silicon_infer::litertlm::vision::{RgbImage, VisionEngine};
    let Ok(path) = std::env::var("SILICON_INFER_LITERTLM_MODEL") else {
        eprintln!("skip: SILICON_INFER_LITERTLM_MODEL unset");
        return;
    };
    let file = LiteRtLmFile::open(&path).expect("open litertlm");
    let engine = VisionEngine::from_file(&file).expect("vision sections");
    // (width, height, pooled soft tokens): wrong integer pooling shows up as a wrong count.
    for (width, height, n_soft) in [(64, 64, 8 * 8), (128, 64, 5 * 11)] {
        let rgb = [30u8, 90, 180].repeat(width * height);
        let out = engine.encode_rgb(&RgbImage { width, height, rgb }, 70).expect("encode");
        assert_eq!(out.n_soft, n_soft);
        assert_eq!(out.embeddings.len(), n_soft * 1536);
        assert_eq!(out.eoi.len(), 1536);
        assert!(out.embeddings.iter().all(|x| x.is_finite()));
    }
}

/// Append-only FlatBuffer writer: children first, then the tables that point at them (the
/// reader treats offsets as signed).
struct Fb(Vec<u8>);

enum Field {
    None,
    Bytes(Vec<u8>),
    Ref(usize),
}

impl Fb {
    fn new(magic: &[u8; 4]) -> Self {
        let mut buf = vec![0u8; 4];
        buf.extend_from_slice(magic);
        Fb(buf)
    }

    fn offset_to(&mut self, target: usize) {
        let rel = target as i64 - self.0.len() as i64;
        self.0.extend_from_slice(&(rel as i32).to_le_bytes());
    }

    fn vector(&mut self, len: usize, bytes: &[u8]) -> usize {
        let pos = self.0.len();
        self.0.extend_from_slice(&(len as u32).to_le_bytes());
        self.0.extend_from_slice(bytes);
        pos
    }

    fn string(&mut self, s: &str) -> usize {
        self.vector(s.len(), s.as_bytes())
    }

    fn i32s(&mut self, v: &[i32]) -> usize {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.vector(v.len(), &bytes)
    }

    fn refs(&mut self, targets: &[usize]) -> usize {
        let pos = self.0.len();
        self.0.extend_from_slice(&(targets.len() as u32).to_le_bytes());
        for &t in targets {
            self.offset_to(t);
        }
        pos
    }

    fn table(&mut self, fields: &[Field]) -> usize {
        let vtable = self.0.len();
        let vlen = 4 + 2 * fields.len();
        let mut slot = 4u16;
        let mut slots = Vec::new();
        for f in fields {
            let size = match f {
                Field::None => 0,
                Field::Bytes(b) => b.len() as u16,
                Field::Ref(_) => 4,
            };
            slots.push(if size == 0 { 0 } else { slot });
            slot += size;
        }
        self.0.extend_from_slice(&(vlen as u16).to_le_bytes());
        self.0.extend_from_slice(&slot.to_le_bytes());
        for s in slots {
            self.0.extend_from_slice(&s.to_le_bytes());
        }
        let tab = self.0.len();
        self.0.extend_from_slice(&((tab - vtable) as i32).to_le_bytes());
        for f in fields {
            match f {
                Field::None => {}
                Field::Bytes(b) => self.0.extend_from_slice(b),
                Field::Ref(t) => self.offset_to(*t),
            }
        }
        tab
    }

    fn finish(mut self, root: usize) -> Vec<u8> {
        self.0[..4].copy_from_slice(&(root as u32).to_le_bytes());
        self.0
    }
}

fn u8f(v: u8) -> Field {
    Field::Bytes(vec![v])
}
fn u32f(v: u32) -> Field {
    Field::Bytes(v.to_le_bytes().to_vec())
}
fn u64f(v: u64) -> Field {
    Field::Bytes(v.to_le_bytes().to_vec())
}

#[test]
fn synthetic_header_with_a_section_and_a_string_item() {
    let mut fb = Fb::new(&[0; 4]);
    let key = fb.string("model_type");
    let text = fb.string("tf_lite_embedder");
    let value = fb.table(&[Field::Ref(text)]);
    let item = fb.table(&[Field::Ref(key), u8f(9), Field::Ref(value)]);
    let items = fb.refs(&[item]);
    let object = fb.table(&[Field::Ref(items), u64f(16384), u64f(32768), u8f(3)]);
    let objects = fb.refs(&[object]);
    let section_metadata = fb.table(&[Field::Ref(objects)]);
    let root = fb.table(&[Field::None, Field::Ref(section_metadata)]);
    let fb = fb.finish(root);

    let mut file = b"LITERTLM".to_vec();
    file.resize(24, 0);
    file.extend_from_slice(&((32 + fb.len()) as u64).to_le_bytes());
    file.extend_from_slice(&fb);

    let sections = parse_header(&file).unwrap();
    assert_eq!(sections.len(), 1);
    assert_eq!(sections[0].data_type, SectionType::TfLiteModel);
    assert_eq!((sections[0].begin, sections[0].end), (16384, 32768));
    assert_eq!(sections[0].model_type(), Some("tf_lite_embedder"));
}

/// `y = x + w`, with `w` a constant in buffer 1 and the graph exposed as signature `add`.
#[test]
fn synthetic_tfl3_model_parses_and_runs() {
    let mut fb = Fb::new(b"TFL3");
    let weights: Vec<u8> = [10.0f32, 20.0].iter().flat_map(|x| x.to_le_bytes()).collect();
    let data = fb.vector(weights.len(), &weights);
    let empty_buffer = fb.table(&[]);
    let weight_buffer = fb.table(&[Field::Ref(data)]);
    let buffers = fb.refs(&[empty_buffer, weight_buffer]);

    let shape = fb.i32s(&[2]);
    let tensors: Vec<usize> = [("x", 0), ("w", 1), ("y", 0)]
        .iter()
        .map(|&(name, buffer)| {
            let name = fb.string(name);
            fb.table(&[Field::Ref(shape), u8f(0), u32f(buffer), Field::Ref(name)])
        })
        .collect();
    let tensors = fb.refs(&tensors);
    let graph_in = fb.i32s(&[0]);
    let graph_out = fb.i32s(&[2]);
    let op_in = fb.i32s(&[0, 1]);
    let op = fb.table(&[u32f(0), Field::Ref(op_in), Field::Ref(graph_out)]);
    let ops = fb.refs(&[op]);
    let subgraph = fb.table(&[
        Field::Ref(tensors),
        Field::Ref(graph_in),
        Field::Ref(graph_out),
        Field::Ref(ops),
    ]);
    let subgraphs = fb.refs(&[subgraph]);

    let add = fb.table(&[u8f(0)]);
    let opcodes = fb.refs(&[add]);

    let (x, y, key) = (fb.string("x"), fb.string("y"), fb.string("add"));
    let input = fb.table(&[Field::Ref(x), u32f(0)]);
    let output = fb.table(&[Field::Ref(y), u32f(2)]);
    let inputs = fb.refs(&[input]);
    let outputs = fb.refs(&[output]);
    let signature = fb.table(&[Field::Ref(inputs), Field::Ref(outputs), Field::Ref(key), Field::None, u32f(0)]);
    let signatures = fb.refs(&[signature]);

    let root = fb.table(&[
        Field::None,
        Field::Ref(opcodes),
        Field::Ref(subgraphs),
        Field::None,
        Field::Ref(buffers),
        Field::None,
        Field::None,
        Field::Ref(signatures),
    ]);
    let bytes = Blob::from(fb.finish(root));

    let model = TfLiteModel::parse(&bytes).unwrap();
    let tensor = &model.subgraphs[0].tensors[1];
    assert_eq!((tensor.name.as_str(), tensor.dtype), ("w", TensorType::Float32));
    let (offset, len) = model.buffer_range(tensor.buffer).unwrap().unwrap();
    assert_eq!(&bytes[offset..offset + len], &weights[..]);
    assert_eq!(model.buffer_range(0).unwrap(), None);

    let x = Value { shape: vec![2], data: Data::f32(vec![1.0, 2.0]) };
    let outs = Interpreter::new(&model, &bytes).run_signature("add", vec![x]).unwrap();
    assert_eq!(outs[0].0, "y");
    assert_eq!(outs[0].1.f32s().unwrap(), vec![11.0, 22.0]);
}

const LCAI_JSON: &[u8] = b"{\"assetVersion\":1}";

/// An `LCAI` header of `header_size` bytes (holding `toc`), then `payload`.
fn lcai_section(toc: &[u8], payload: &[u8]) -> Vec<u8> {
    let header_size = 16 + toc.len() + 8;
    let mut s = vec![0u8; 16];
    s.extend_from_slice(&(header_size as u32).to_le_bytes());
    s.extend_from_slice(&[0; 4]);
    s.extend_from_slice(b"LCAI");
    s.extend_from_slice(&[0; 4]);
    s.extend_from_slice(toc);
    s.resize(16 + header_size + 4, 0);
    s.extend_from_slice(payload);
    s
}

fn lcai_file<'a>(files: &'a [(String, Vec<u8>)], name: &str) -> &'a [u8] {
    &files.iter().find(|(n, _)| n == name).expect(name).1
}

#[test]
fn lcai_is_read_from_its_toc() {
    // No `MLIR22` or `assetVersion` here, so the scan fallback could not produce this.
    let files: [(&str, &[u8]); 3] =
        [("main.hash", b"hash"), ("main.mlirb", b"program"), ("metadata.json", b"\0{}")];
    let (mut toc, mut payload) = (Vec::new(), Vec::new());
    for (name, data) in files {
        toc.extend_from_slice(&(name.len() as u32).to_le_bytes());
        toc.extend_from_slice(name.as_bytes());
        toc.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        toc.extend_from_slice(&(data.len() as u64).to_le_bytes());
        payload.extend_from_slice(data);
    }
    let asset = extract_lcai(&lcai_section(&toc, &payload)).unwrap();
    assert_eq!(lcai_file(&asset.files, "main.hash"), b"hash");
    assert_eq!(lcai_file(&asset.files, "main.mlirb"), b"program");
    assert_eq!(lcai_file(&asset.files, "metadata.json"), b"{}");
}

#[test]
fn lcai_without_a_toc_is_scanned() {
    let hash = [7u8; 32];
    let mlir = b"hdrMLIR22body";
    let mut payload = hash.to_vec();
    payload.extend_from_slice(mlir);
    payload.extend_from_slice(&[0, 0, 0]);
    payload.extend_from_slice(LCAI_JSON);
    payload.extend_from_slice(&[0, 0]);
    let asset = extract_lcai(&lcai_section(&[], &payload)).unwrap();
    assert_eq!(lcai_file(&asset.files, "main.hash"), hash);
    assert_eq!(lcai_file(&asset.files, "main.mlirb"), mlir);
    assert_eq!(lcai_file(&asset.files, "metadata.json"), LCAI_JSON);
}

#[test]
fn llm_metadata_fields() {
    fn field(n: u8, body: &[u8]) -> Vec<u8> {
        let mut v = vec![n << 3 | 2, body.len() as u8];
        v.extend_from_slice(body);
        v
    }
    let mut buf = field(1, &[0x08, 2]);
    buf.extend(field(2, &[0x08, 1]));
    buf.extend(field(2, &[0x08, 106]));
    buf.extend([5 << 3, 0x80, 0x20]); // max_num_tokens = 4096
    buf.extend(field(7, b"{{ x }}"));
    let channel = [field(1, b"thought"), field(2, b"<|channel>"), field(3, b"<channel|>")].concat();
    buf.extend(field(8, &channel));

    let meta = parse_llm_metadata(&buf).unwrap();
    assert_eq!(meta.start_token_id, Some(2));
    assert_eq!(meta.stop_token_ids, vec![1, 106]);
    assert_eq!(meta.max_num_tokens, Some(4096));
    assert_eq!(meta.jinja_template, "{{ x }}");
    assert_eq!(meta.thought_channel, "thought");
    assert_eq!(meta.thought_start, "<|channel>");
    assert_eq!(meta.thought_end, "<channel|>");
}

/// Position `pos` of a `dim`-wide rotary table: the first `rotary` of the `dim / 2`
/// frequencies rotate, the rest are identity, and both halves repeat with `sin` negated in
/// the first (the `rotate_half` sign folded in).
fn check_rope(cos: &[f32], sin: &[f32], pos: i32, dim: usize, rotary: usize, theta: f64) {
    assert_eq!((cos.len(), sin.len()), (dim, dim));
    let half = dim / 2;
    for k in 0..half {
        let angle = if k < rotary { pos as f64 * theta.powf(-2.0 * k as f64 / dim as f64) } else { 0.0 };
        let (s, c) = angle.sin_cos();
        for (got, want) in [(cos[k], c), (cos[k + half], c), (sin[k], -s), (sin[k + half], s)] {
            assert!((got as f64 - want).abs() < 2e-3, "pos {pos} dim {dim} k {k}: {got} vs {want}");
        }
        assert!((cos[k] * cos[k] + sin[k] * sin[k] - 1.0).abs() < 1e-4);
    }
}

/// Runs the real RoPE and mask graphs on the CPU interpreter; does not need Core AI.
#[test]
fn real_model_rope_and_mask_when_env_set() {
    let Ok(path) = std::env::var("SILICON_INFER_LITERTLM_MODEL") else {
        eprintln!("skip: SILICON_INFER_LITERTLM_MODEL unset");
        return;
    };
    let file = LiteRtLmFile::open(&path).expect("open litertlm");
    let bytes = file.section_blob("tf_lite_aux").unwrap();
    let model = TfLiteModel::parse(&bytes).unwrap();
    let aux = Interpreter::new(&model, &bytes);
    let named = |outs: &[(String, Value)], name: &str| {
        outs.iter().find(|(n, _)| n == name).expect(name).1.f32s().unwrap()
    };

    for pos in [0, 1, 100, 4095] {
        let input = Value { shape: vec![1], data: Data::I32(vec![pos]) };
        let outs = aux.run_signature("decode_rope", vec![input]).unwrap();
        let (cos, sin) = (named(&outs, "pos_emb_cos"), named(&outs, "pos_emb_sin"));
        check_rope(&cos, &sin, pos, 512, 64, 1e6);
        let (cos, sin) = (named(&outs, "pos_emb_local_cos"), named(&outs, "pos_emb_local_sin"));
        check_rope(&cos, &sin, pos, 256, 128, 1e4);
    }

    // Columns are the cache slots followed by the 128 tokens of this chunk. The local cache
    // is a 544-slot ring of which a query sees the last 512 positions, itself included.
    const CHUNK: usize = 128;
    const N_VALID: usize = 100;
    for t in [0usize, 100, 530, 600, 3000] {
        let mut valid = vec![false; CHUNK];
        valid[..N_VALID].fill(true);
        let outs = aux
            .run_signature(
                "prefill_mask_128",
                vec![
                    Value { shape: vec![1, CHUNK], data: Data::I32(vec![5; CHUNK]) },
                    Value { shape: vec![], data: Data::I32(vec![t as i32]) },
                    Value { shape: vec![1, CHUNK], data: Data::Bool(valid) },
                ],
            )
            .unwrap();
        for (name, cache, window) in [("mask_global", 4096, None), ("mask_local", 544, Some(512))] {
            let mask = named(&outs, name);
            let width = cache + CHUNK;
            assert_eq!(mask.len(), CHUNK * width, "{name}");
            for (row, got) in mask.chunks(width).enumerate() {
                let query = t + row;
                for (col, &v) in got.iter().enumerate() {
                    // The position held by this column, if it has been written yet.
                    let key = if col >= cache {
                        Some(t + col - cache)
                    } else {
                        (col < t).then(|| col + (t - 1 - col) / cache * cache)
                    };
                    let visible = row < N_VALID
                        && key.is_some_and(|k| k <= query && window.is_none_or(|w| k + w > query));
                    assert_eq!(v == 0.0, visible, "{name} t={t} row={row} col={col} value={v}");
                    assert!(v == 0.0 || v <= -100.0, "{name} value {v}");
                }
            }
        }
    }
}

/// Greedy generation on the Neural Engine, including a prompt longer than the local window.
#[test]
fn real_model_text_when_env_set() {
    use silicon_infer::chat::{ChatMessage, StopCriteria};
    use silicon_infer::litertlm::gemma4::Gemma4Engine;
    use silicon_infer::sampler::Sampler;

    let Ok(path) = std::env::var("SILICON_INFER_LITERTLM_MODEL") else {
        eprintln!("skip: SILICON_INFER_LITERTLM_MODEL unset");
        return;
    };
    let mut engine = Gemma4Engine::load(path.as_ref()).expect("load engine");
    engine.set_enable_thinking(false);
    let mut stop = StopCriteria::default_for_tokenizer(&engine.tokenizer, Vec::new());
    stop.stop_token_ids.extend(engine.metadata.stop_token_ids.iter().map(|&id| id as u32));
    stop.stop_token_ids.extend(engine.tokenizer.token_id("<turn|>"));

    let mut ask = |question: &str| {
        let template = engine.template.as_ref().expect("chat template");
        let rendered = template.render(&[ChatMessage::user(question)], None).unwrap();
        let ids = engine.encode_prompt(&rendered, true);
        let mut generated = Vec::new();
        engine
            .generate(&ids, 64, &mut Sampler::greedy(), &stop, |id, _| {
                generated.push(id);
                true
            })
            .expect("generate");
        let text = engine.tokenizer.decode(&generated);
        eprintln!("[{} prompt tokens] {text:?}", ids.len());
        (ids.len(), text.rsplit("<channel|>").next().unwrap().to_string())
    };

    let (_, answer) = ask("What is the capital of France?");
    assert!(answer.contains("Paris"), "{answer}");

    let filler: String = (1..=60)
        .map(|i| format!("Log entry {i}: the weather was calm and nothing unusual happened. "))
        .collect();
    let long = format!(
        "The password for the vault is MARIGOLD. Remember it.\n\n{filler}\n\nWhat is the password for the vault?"
    );
    let (n_prompt, answer) = ask(&long);
    assert!(n_prompt > 600, "prompt is only {n_prompt} tokens");
    assert!(answer.to_uppercase().contains("MARIGOLD"), "{answer}");
}

/// The native KV write must leave the caches as the bundle's own `*_cache_update` graphs do.
/// Run it in release: each graph rewrites all 32 MB of cache.
#[test]
fn real_model_kv_update_when_env_set() {
    use silicon_infer::litertlm::gemma4::write_kv_cache;
    use std::sync::Arc;

    let Ok(path) = std::env::var("SILICON_INFER_LITERTLM_MODEL") else {
        eprintln!("skip: SILICON_INFER_LITERTLM_MODEL unset");
        return;
    };
    let file = LiteRtLmFile::open(&path).expect("open litertlm");
    let bytes = file.section_blob("tf_lite_aux").unwrap();
    let model = TfLiteModel::parse(&bytes).unwrap();
    let aux = Interpreter::new(&model, &bytes);

    /// Finite F16 bit patterns, both signs, subnormals included.
    fn random_f16(seed: &mut u64, n: usize) -> Vec<u16> {
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                let bits = *seed as u16;
                if bits & 0x7c00 == 0x7c00 { bits ^ 0x0400 } else { bits }
            })
            .collect()
    }
    fn value(shape: [usize; 4], data: &[u16]) -> Value {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        Value { shape: shape.to_vec(), data: Data::F16(Arc::new(data.to_vec())) }
    }
    const NAMES: [&str; 4] = ["kv_cache_k_0", "kv_cache_k_1", "kv_cache_v_0", "kv_cache_v_1"];
    let shapes = |local: usize, global: usize| {
        [[12, 1, local, 256], [3, 1, global, 512], [12, 1, 256, local], [3, 1, 512, global]]
    };

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let cache_shapes = shapes(544, 4096);
    let cache = cache_shapes.map(|s| random_f16(&mut seed, s.iter().product()));

    // (graph, tokens per call, first position, valid tokens)
    let mut cases = Vec::new();
    for pos in [0, 543, 544, 1088 + 7, 4094, 4095] {
        cases.push(("decode_cache_update", 1usize, pos, 1usize));
    }
    cases.push(("decode_cache_update", 1, 600, 0));
    // The graphs put a chunk's global slice at `min(start, 4096 - 128)`, so they only agree with
    // the positions up to start 3968; the engine's chunks start at multiples of 128.
    for (pos, n_valid) in [(0, 128), (500, 128), (1040, 128), (3968, 128), (530, 100), (3968, 100)] {
        cases.push(("prefill_cache_update_128", 128, pos, n_valid));
    }

    for (graph, t, start, n_valid) in cases {
        let slice_shapes = shapes(t, t);
        let slices = slice_shapes.map(|s| random_f16(&mut seed, s.iter().product()));
        let pos: Vec<i32> = (start..).take(t).collect();
        let valid: Vec<bool> = (0..t).map(|i| i < n_valid).collect();

        let mut inputs = vec![Value { shape: vec![t], data: Data::I32(pos.clone()) }];
        inputs.extend((0..4).map(|i| value(cache_shapes[i], &cache[i])));
        inputs.extend((0..4).map(|i| value(slice_shapes[i], &slices[i])));
        inputs.push(Value { shape: vec![1, t], data: Data::Bool(valid.clone()) });
        let outs = aux.run_signature(graph, inputs).unwrap();

        let mut native = cache.clone();
        let [a, b, c, d] = &mut native;
        write_kv_cache([a, b, c, d], [&slices[0], &slices[1], &slices[2], &slices[3]], &pos, &valid)
            .unwrap();
        for (i, name) in NAMES.iter().enumerate() {
            let got = &outs.iter().find(|(n, _)| n == name).expect(name).1;
            let Data::F16(want) = &got.data else { panic!("{name} is not F16") };
            assert_eq!(want.len(), native[i].len(), "{graph} {name}");
            // The local caches pass through F32 and a matmul, which may drop the sign of zero.
            let differs = |(a, b): (&u16, &u16)| a != b && (a | b) & 0x7fff != 0;
            let bad = native[i].iter().zip(want.iter()).position(differs);
            assert_eq!(bad, None, "{graph} {name}: start {start}, {n_valid} valid");
        }
    }

    // A valid position past the last slot is an error, and nothing is written.
    let mut native = cache.clone();
    let slices = shapes(1, 1).map(|s| random_f16(&mut seed, s.iter().product()));
    let [a, b, c, d] = &mut native;
    let result = write_kv_cache(
        [a, b, c, d],
        [&slices[0], &slices[1], &slices[2], &slices[3]],
        &[4096],
        &[true],
    );
    assert!(result.is_err());
    assert!(native == cache);
}
