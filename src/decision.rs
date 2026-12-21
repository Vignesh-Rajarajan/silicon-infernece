//! Single-pass NVIDIA Nemotron decision scoring (`--decide`).
//!
//! Builds the checkpoint `systemone` prompt (JSON state/question/options + `<SPECIAL_101>`
//! state separator + trailing `<SPECIAL_100>` mask), then softmaxes the mask-token logits
//! over the configured option-code labels.

use std::io;

use minijinja::{context, Environment};
use serde_json::{Map, Value};

use crate::model::llama::{DecisionConfig, LlamaConfig};
use crate::tokenizer::Tokenizer;

/// One scored decision option.
#[derive(Debug, Clone)]
pub struct DecisionScore {
    pub code: String,
    pub token_id: u32,
    pub logit: f32,
    pub prob: f32,
}

/// Result of a single bidirectional decision read.
#[derive(Debug, Clone)]
pub struct DecisionResult {
    pub choice: String,
    pub scores: Vec<DecisionScore>,
}

/// Renders the systemone chat template for one `decision_part`.
pub fn render_systemone(
    template: &str,
    decision_part: Option<&str>,
    decision_content: &str,
) -> io::Result<String> {
    let mut env = Environment::new();
    env.add_template("systemone", template).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("systemone template compile error: {e}"),
        )
    })?;
    let tmpl = env.get_template("systemone").map_err(|e| {
        io::Error::new(
            io::ErrorKind::Other,
            format!("missing compiled systemone template: {e}"),
        )
    })?;
    let rendered = match decision_part {
        Some(part) => tmpl.render(context!(
            decision_part => part,
            decision_content => decision_content,
        )),
        None => tmpl.render(context!(decision_content => decision_content)),
    }
    .map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("systemone template render error: {e}"),
        )
    })?;
    Ok(rendered)
}

fn parse_state_value(state: &str) -> Value {
    let trimmed = state.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        serde_json::from_str(trimmed).unwrap_or_else(|_| Value::String(state.to_string()))
    } else {
        Value::String(state.to_string())
    }
}

/// Python `json.dumps` default: `", "` / `": "` separators, insertion-order objects.
fn py_json_dumps(value: &Value) -> String {
    match value {
        Value::Null => "null".to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()),
        Value::Array(items) => {
            let inner = items.iter().map(py_json_dumps).collect::<Vec<_>>().join(", ");
            format!("[{inner}]")
        }
        Value::Object(map) => {
            let inner = map
                .iter()
                .map(|(k, v)| {
                    format!(
                        "{}: {}",
                        serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string()),
                        py_json_dumps(v)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            format!("{{{inner}}}")
        }
    }
}

fn encode_state_json(state: &str) -> io::Result<String> {
    let mut state_obj = Map::new();
    state_obj.insert("state".to_string(), parse_state_value(state));
    let mut state_json = py_json_dumps(&Value::Object(state_obj));
    if state_json.ends_with('}') {
        state_json.pop();
    }
    Ok(state_json)
}

fn encode_question_json(
    question: &str,
    codes: &[String],
    option_labels: &[String],
) -> io::Result<String> {
    if codes.len() != option_labels.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Mismatched decision option codes ({}) and labels ({})",
                codes.len(),
                option_labels.len()
            ),
        ));
    }
    let mut options = Vec::with_capacity(option_labels.len());
    for (code, label) in codes.iter().zip(option_labels.iter()) {
        let mut opt = Map::new();
        opt.insert("code".to_string(), Value::String(code.clone()));
        opt.insert("label".to_string(), Value::String(label.clone()));
        opt.insert("meaning".to_string(), Value::String(label.clone()));
        options.push(Value::Object(opt));
    }
    let mut question_obj = Map::new();
    question_obj.insert("question".to_string(), Value::String(question.to_string()));
    question_obj.insert("options".to_string(), Value::Array(options));
    Ok(py_json_dumps(&Value::Object(question_obj)))
}

/// Builds the official JSON decision prompt:
/// `{"state": ...<SPECIAL_101>, "question": ..., "options": [...]}` wrapped by systemone.
pub fn build_decision_prompt(
    cfg: &DecisionConfig,
    state: &str,
    question: &str,
    option_labels: &[String],
) -> io::Result<(String, String)> {
    let codes: Vec<String> = cfg.labels.iter().take(option_labels.len()).cloned().collect();
    if codes.len() != option_labels.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Need {} decision labels, model only has {}",
                option_labels.len(),
                cfg.labels.len()
            ),
        ));
    }

    let state_json = encode_state_json(state)?;
    let question_json = encode_question_json(question, &codes, option_labels)?;
    let question_tail = format!(", {}", &question_json[1..]);

    let state_part = render_systemone(&cfg.systemone_template, Some("state"), &state_json)?;
    let question_part = render_systemone(&cfg.systemone_template, Some("question"), &question_tail)?;
    Ok((state_part, question_part))
}

/// Tokenizes a decision prompt. Control tokens in user content stay ordinary text;
/// `<SPECIAL_101>` is inserted as a real separator between state and question parts.
pub fn encode_decision_prompt(
    tok: &Tokenizer,
    cfg: &DecisionConfig,
    prompt: &str,
    state: Option<&str>,
    question: Option<&str>,
    option_labels: &[String],
) -> io::Result<Vec<u32>> {
    if prompt.contains("<SPECIAL_100>") && state.is_none() && question.is_none() {
        let mut ids = tok.encode(prompt);
        if ids.last().copied() != Some(cfg.mask_token_id) {
            ids.push(cfg.mask_token_id);
        }
        return Ok(ids);
    }

    if let (Some(state), Some(question)) = (state, question) {
        let labels = if option_labels.is_empty() {
            vec!["yes".to_string(), "no".to_string()]
        } else {
            option_labels.to_vec()
        };
        let codes: Vec<String> = cfg.labels.iter().take(labels.len()).cloned().collect();
        if codes.len() != labels.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Need {} decision labels, model only has {}",
                    labels.len(),
                    cfg.labels.len()
                ),
            ));
        }

        let state_json = encode_state_json(state)?;
        let question_json = encode_question_json(question, &codes, &labels)?;
        let question_tail = format!(", {}", &question_json[1..]);

        let state_part = render_systemone(&cfg.systemone_template, Some("state"), &state_json)?;
        let question_part =
            render_systemone(&cfg.systemone_template, Some("question"), &question_tail)?;

        let prefix = state_part
            .strip_suffix(&state_json)
            .unwrap_or(state_part.as_str());
        let mut ids = tok.encode(prefix);
        ids.extend(tok.encode_ordinary(&state_json));
        ids.push(cfg.state_end_token_id);

        let suffix = question_part.strip_prefix(&question_tail).unwrap_or("");
        ids.extend(tok.encode_ordinary(&question_tail));
        ids.extend(tok.encode(suffix));
        return Ok(ids);
    }

    let content = if let Some(q) = question {
        q
    } else if let Some(s) = state {
        s
    } else {
        prompt
    };
    let rendered = render_systemone(&cfg.systemone_template, None, content)?;
    if let Some(pos) = rendered.find(content) {
        let mut ids = tok.encode(&rendered[..pos]);
        ids.extend(tok.encode_ordinary(content));
        ids.extend(tok.encode(&rendered[pos + content.len()..]));
        Ok(ids)
    } else {
        Ok(tok.encode(&rendered))
    }
}

/// Softmax over the selected label logits (`temperature` from the decision config).
pub fn score_labels(
    logits: &[f32],
    cfg: &DecisionConfig,
    option_codes: Option<&[String]>,
    temperature: f32,
) -> io::Result<DecisionResult> {
    let temp = if temperature > 0.0 { temperature } else { 1.0 };
    let mut selected: Vec<(String, u32)> = Vec::new();
    if let Some(codes) = option_codes {
        for code in codes {
            let idx = cfg
                .labels
                .iter()
                .position(|l| l == code)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Unknown decision option code '{code}'"),
                    )
                })?;
            selected.push((cfg.labels[idx].clone(), cfg.label_token_ids[idx]));
        }
    } else {
        selected = cfg
            .labels
            .iter()
            .cloned()
            .zip(cfg.label_token_ids.iter().copied())
            .collect();
    }
    if selected.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "No decision labels selected",
        ));
    }

    let mut max_logit = f32::NEG_INFINITY;
    let mut raw = Vec::with_capacity(selected.len());
    for (code, tid) in &selected {
        let logit = *logits.get(*tid as usize).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Label token id {tid} is outside vocab"),
            )
        })? / temp;
        max_logit = max_logit.max(logit);
        raw.push((code.clone(), *tid, logit));
    }
    let mut denom = 0.0f32;
    let mut scores: Vec<DecisionScore> = raw
        .into_iter()
        .map(|(code, token_id, logit)| {
            let e = (logit - max_logit).exp();
            denom += e;
            DecisionScore {
                code,
                token_id,
                logit,
                prob: e,
            }
        })
        .collect();
    for s in &mut scores {
        s.prob /= denom;
    }
    let best = scores
        .iter()
        .max_by(|a, b| a.prob.total_cmp(&b.prob).then_with(|| b.code.cmp(&a.code)))
        .unwrap();
    Ok(DecisionResult {
        choice: best.code.clone(),
        scores,
    })
}

pub fn default_temperature(cfg: &LlamaConfig) -> f32 {
    cfg.decision
        .as_ref()
        .map(|d| d.temp_choice)
        .unwrap_or(1.0)
}
