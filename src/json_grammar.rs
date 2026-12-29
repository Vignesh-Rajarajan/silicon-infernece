//! Forces a reply to be JSON that fits a schema: a byte-level state machine the sampler asks
//! before choosing each token.
//!
//! Supported: `type`, `properties`, `required`, `additionalProperties` (boolean), `items`,
//! `enum` and `const`; anything else is refused. An object with declared `properties` gets only
//! those, which every such schema accepts.

use std::sync::Arc;

use serde_json::Value;

/// Consecutive whitespace bytes allowed between JSON tokens, so a reply cannot pad forever.
const MAX_SPACE: u8 = 16;
/// The same before the document starts: room for the blank line after the thinking.
const MAX_LEADING_SPACE: u8 = 2;
/// Nesting allowed inside values the schema leaves open.
const MAX_DEPTH: usize = 64;
/// Characters after which a number must end, so that it cannot grow forever.
const MAX_NUMBER: u8 = 32;

type NodeId = usize;

#[derive(Debug)]
enum Node {
    Any,
    /// Keys as written, quotes included. `props: None` takes any keys.
    Object { props: Option<Vec<(Vec<u8>, NodeId)>>, required: u64 },
    Array(NodeId),
    String,
    Number { integer: bool },
    Literal(Vec<Vec<u8>>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Text {
    Plain,
    Escape,
    Hex(u8),
    /// Continuation bytes still due in a UTF-8 character.
    Utf8(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Digits {
    Sign,
    Zero,
    Whole,
    Point,
    Fraction,
    Exp,
    ExpSign,
    ExpValue,
}

impl Digits {
    fn complete(self) -> bool {
        matches!(self, Self::Zero | Self::Whole | Self::Fraction | Self::ExpValue)
    }

    fn next(self, b: u8, integer: bool) -> Option<Self> {
        Some(match (self, b) {
            (Self::Sign, b'0') => Self::Zero,
            (Self::Sign, b'1'..=b'9') | (Self::Whole, b'0'..=b'9') => Self::Whole,
            (Self::Zero | Self::Whole, b'.') if !integer => Self::Point,
            (Self::Point | Self::Fraction, b'0'..=b'9') => Self::Fraction,
            (Self::Zero | Self::Whole | Self::Fraction, b'e' | b'E') if !integer => Self::Exp,
            (Self::Exp, b'+' | b'-') => Self::ExpSign,
            (Self::Exp | Self::ExpSign | Self::ExpValue, b'0'..=b'9') => Self::ExpValue,
            _ => return None,
        })
    }
}

/// What is left to do, innermost last.
#[derive(Debug, Clone)]
enum Frame {
    Value(NodeId),
    /// After `{`.
    ObjectStart { node: NodeId },
    /// After `,` in an object.
    KeyDue { node: NodeId, used: u64 },
    /// Inside a declared key.
    Key { node: NodeId, used: u64, buf: Vec<u8> },
    Colon { value: NodeId },
    ObjectNext { node: NodeId, used: u64 },
    ArrayStart { item: NodeId },
    ArrayNext { item: NodeId },
    Str(Text),
    Num { state: Digits, integer: bool, len: u8 },
    Literal { node: NodeId, buf: Vec<u8> },
}

/// A partly written JSON document. Cloning is how a token is tried out.
#[derive(Debug, Clone)]
pub struct Grammar {
    nodes: Arc<Vec<Node>>,
    stack: Vec<Frame>,
    space: u8,
}

/// The nodes open values refer to, at the front of every grammar.
const ANY: NodeId = 0;
const TRUE: NodeId = 1;
const FALSE: NodeId = 2;
const NULL: NodeId = 3;
const OPEN_OBJECT: NodeId = 4;

fn open_nodes() -> Vec<Node> {
    let word = |w: &str| Node::Literal(vec![w.as_bytes().to_vec()]);
    vec![Node::Any, word("true"), word("false"), word("null"), Node::Object { props: None, required: 0 }]
}

impl Grammar {
    /// Any JSON object (`response_format: json_object`).
    pub fn any_object() -> Self {
        Self::with(open_nodes(), OPEN_OBJECT)
    }

    pub fn from_schema(schema: &Value) -> Result<Self, String> {
        let mut nodes = open_nodes();
        let root = compile(schema, &mut nodes)?;
        Ok(Self::with(nodes, root))
    }

    fn with(nodes: Vec<Node>, root: NodeId) -> Self {
        Self { nodes: Arc::new(nodes), stack: vec![Frame::Value(root)], space: 0 }
    }

    /// Appends `bytes`; false, leaving the grammar unusable, if no document starts that way.
    pub fn push_all(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.push(b))
    }

    /// True when what has been written is a whole document.
    pub fn is_complete(&self) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Num { state, .. }] => state.complete(),
            [Frame::Literal { node, buf }] => matches!(&self.nodes[*node], Node::Literal(o) if o.contains(buf)),
            _ => false,
        }
    }

    fn push(&mut self, b: u8) -> bool {
        let spacing = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
        loop {
            let Some(frame) = self.stack.pop() else { return false };
            // Whitespace goes between tokens, never inside one.
            let between = !matches!(
                frame,
                Frame::Key { .. } | Frame::Str(_) | Frame::Num { .. } | Frame::Literal { .. }
            );
            if spacing && between {
                self.stack.push(frame);
                self.space += 1;
                let leading = matches!(self.stack.as_slice(), [Frame::Value(_)]);
                return self.space <= if leading { MAX_LEADING_SPACE } else { MAX_SPACE };
            }
            self.space = 0;
            match frame {
                Frame::Value(node) => return self.start(node, b),
                Frame::ObjectStart { node } => {
                    return match b {
                        b'}' => self.required(node) == 0,
                        b'"' => self.key(node, 0),
                        _ => false,
                    }
                }
                Frame::KeyDue { node, used } => return b == b'"' && self.key(node, used),
                Frame::Key { node, used, mut buf } => {
                    buf.push(b);
                    let Node::Object { props: Some(props), .. } = &self.nodes[node] else { return false };
                    let open = |i: usize| used & (1 << i) == 0;
                    let mut possible = false;
                    for (i, (key, value)) in props.iter().enumerate().filter(|(i, _)| open(*i)) {
                        if *key == buf {
                            let value = *value;
                            self.stack.push(Frame::ObjectNext { node, used: used | 1 << i });
                            self.stack.push(Frame::Colon { value });
                            return true;
                        }
                        possible |= key.starts_with(&buf);
                    }
                    self.stack.push(Frame::Key { node, used, buf });
                    return possible;
                }
                Frame::Colon { value } => {
                    self.stack.push(Frame::Value(value));
                    return b == b':';
                }
                Frame::ObjectNext { node, used } => {
                    let Node::Object { props, required } = &self.nodes[node] else { return false };
                    let more = props.as_ref().is_none_or(|p| used.count_ones() < p.len() as u32);
                    return match b {
                        b'}' => required & !used == 0,
                        b',' if more => {
                            self.stack.push(Frame::KeyDue { node, used });
                            true
                        }
                        _ => false,
                    };
                }
                Frame::ArrayStart { item } => {
                    if b == b']' {
                        return true;
                    }
                    self.stack.push(Frame::ArrayNext { item });
                    return self.start(item, b);
                }
                Frame::ArrayNext { item } => {
                    return match b {
                        b']' => true,
                        b',' => {
                            self.stack.push(Frame::ArrayNext { item });
                            self.stack.push(Frame::Value(item));
                            true
                        }
                        _ => false,
                    }
                }
                Frame::Str(text) => return self.text(text, b),
                Frame::Num { state, integer, len } => match state.next(b, integer).filter(|_| len < MAX_NUMBER || !state.complete()) {
                    Some(state) => {
                        self.stack.push(Frame::Num { state, integer, len: len.saturating_add(1) });
                        return true;
                    }
                    // The number ended; `b` belongs to what follows it.
                    None if state.complete() => continue,
                    None => return false,
                },
                Frame::Literal { node, mut buf } => {
                    let Node::Literal(options) = &self.nodes[node] else { return false };
                    buf.push(b);
                    if options.iter().any(|o| o.starts_with(&buf)) {
                        // Finished at once unless a longer option continues it.
                        let longer = options.iter().any(|o| o.len() > buf.len() && o.starts_with(&buf));
                        if longer || !options.contains(&buf) {
                            self.stack.push(Frame::Literal { node, buf });
                        }
                        return true;
                    }
                    buf.pop();
                    if options.contains(&buf) {
                        continue;
                    }
                    return false;
                }
            }
        }
    }

    fn required(&self, node: NodeId) -> u64 {
        match self.nodes[node] {
            Node::Object { required, .. } => required,
            _ => 0,
        }
    }

    /// The opening quote of a key has been read.
    fn key(&mut self, node: NodeId, used: u64) -> bool {
        match &self.nodes[node] {
            Node::Object { props: Some(props), .. } => {
                self.stack.push(Frame::Key { node, used, buf: vec![b'"'] });
                !props.is_empty()
            }
            _ => {
                self.stack.push(Frame::ObjectNext { node, used });
                self.stack.push(Frame::Colon { value: ANY });
                self.stack.push(Frame::Str(Text::Plain));
                true
            }
        }
    }

    /// The first byte of a value of kind `node`.
    fn start(&mut self, node: NodeId, b: u8) -> bool {
        if self.stack.len() >= MAX_DEPTH {
            return false;
        }
        let number = |integer| {
            let state = match b {
                b'-' => Digits::Sign,
                b'0' => Digits::Zero,
                b'1'..=b'9' => Digits::Whole,
                _ => return None,
            };
            Some(Frame::Num { state, integer, len: 1 })
        };
        let frame = match &self.nodes[node] {
            Node::Object { .. } => (b == b'{').then_some(Frame::ObjectStart { node }),
            Node::Array(item) => (b == b'[').then_some(Frame::ArrayStart { item: *item }),
            Node::String => (b == b'"').then_some(Frame::Str(Text::Plain)),
            Node::Number { integer } => number(*integer),
            Node::Literal(options) => {
                if !options.iter().any(|o| o.first() == Some(&b)) {
                    return false;
                }
                let buf = vec![b];
                if options.contains(&buf) && !options.iter().any(|o| o.len() > 1 && o[0] == b) {
                    return true;
                }
                Some(Frame::Literal { node, buf })
            }
            Node::Any => match b {
                b'{' => Some(Frame::ObjectStart { node: OPEN_OBJECT }),
                b'[' => Some(Frame::ArrayStart { item: ANY }),
                b'"' => Some(Frame::Str(Text::Plain)),
                b't' => Some(Frame::Literal { node: TRUE, buf: vec![b] }),
                b'f' => Some(Frame::Literal { node: FALSE, buf: vec![b] }),
                b'n' => Some(Frame::Literal { node: NULL, buf: vec![b] }),
                _ => number(false),
            },
        };
        match frame {
            Some(frame) => {
                self.stack.push(frame);
                true
            }
            None => false,
        }
    }

    fn text(&mut self, state: Text, b: u8) -> bool {
        let next = match (state, b) {
            (Text::Plain, b'"') => return true,
            (Text::Plain, b'\\') => Text::Escape,
            (Text::Plain, 0x20..=0x7f) => Text::Plain,
            (Text::Plain, 0xc2..=0xdf) => Text::Utf8(1),
            (Text::Plain, 0xe0..=0xef) => Text::Utf8(2),
            (Text::Plain, 0xf0..=0xf4) => Text::Utf8(3),
            (Text::Utf8(1), 0x80..=0xbf) => Text::Plain,
            (Text::Utf8(n), 0x80..=0xbf) => Text::Utf8(n - 1),
            (Text::Escape, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Text::Plain,
            (Text::Escape, b'u') => Text::Hex(4),
            (Text::Hex(1), c) if c.is_ascii_hexdigit() => Text::Plain,
            (Text::Hex(n), c) if c.is_ascii_hexdigit() => Text::Hex(n - 1),
            _ => return false,
        };
        self.stack.push(Frame::Str(next));
        true
    }
}

/// A grammar applied to one reply.
#[derive(Debug, Clone)]
pub struct Constraint {
    grammar: Grammar,
    /// Each token's bytes; empty for tokens that may not appear inside the document.
    tokens: Arc<Vec<Vec<u8>>>,
    /// Tokens that may follow a whole document.
    enders: Vec<u32>,
    phase: Phase,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Free until this token: the end of the thinking.
    Waiting(u32),
    Writing,
    Done,
}

impl Constraint {
    /// `start_after`: the token after which the document begins, if not at once.
    pub fn new(grammar: Grammar, tokens: Arc<Vec<Vec<u8>>>, enders: Vec<u32>, start_after: Option<u32>) -> Self {
        let phase = start_after.map_or(Phase::Writing, Phase::Waiting);
        Self { grammar, tokens, enders, phase }
    }

    pub fn is_active(&self) -> bool {
        self.phase == Phase::Writing
    }

    /// The test `is_active` candidates must pass. Most tokens fail on their first byte, which is
    /// worked out once per byte.
    pub fn filter(&self) -> impl FnMut(u32) -> bool + '_ {
        let complete = self.grammar.is_complete();
        let mut first: [Option<bool>; 256] = [None; 256];
        move |id| {
            if self.enders.contains(&id) {
                return complete;
            }
            let Some(bytes) = self.tokens.get(id as usize) else { return false };
            let Some(&head) = bytes.first() else { return false };
            *first[head as usize].get_or_insert_with(|| self.grammar.clone().push_all(&[head]))
                && self.grammar.clone().push_all(bytes)
        }
    }

    /// Where to go if no token passes the filter, which only an odd vocabulary would cause.
    pub fn fallback(&self) -> u32 {
        self.enders[0]
    }

    /// Records the token chosen.
    pub fn advance(&mut self, token: u32) {
        match self.phase {
            Phase::Waiting(start) if token == start => self.phase = Phase::Writing,
            Phase::Writing if self.enders.contains(&token) => self.phase = Phase::Done,
            Phase::Writing => {
                let bytes = self.tokens.get(token as usize).map_or(&[][..], Vec::as_slice);
                if !self.grammar.push_all(bytes) {
                    self.phase = Phase::Done;
                }
            }
            _ => {}
        }
    }
}

fn compile(schema: &Value, nodes: &mut Vec<Node>) -> Result<NodeId, String> {
    let Some(map) = schema.as_object() else {
        return match schema {
            Value::Bool(true) => Ok(ANY),
            _ => Err("a JSON schema must be an object".into()),
        };
    };
    const KNOWN: [&str; 11] = [
        "type", "properties", "required", "additionalProperties", "items", "enum", "const",
        "title", "description", "default", "$schema",
    ];
    if let Some(key) = map.keys().find(|k| !KNOWN.contains(&k.as_str())) {
        return Err(format!("unsupported JSON schema keyword `{key}`"));
    }
    if map.get("additionalProperties").is_some_and(|v| !v.is_boolean()) {
        return Err("`additionalProperties` must be true or false".into());
    }
    let literal = |v: &Value| v.to_string().into_bytes();
    let node = if let Some(value) = map.get("const") {
        Node::Literal(vec![literal(value)])
    } else if let Some(values) = map.get("enum") {
        let values = values.as_array().filter(|v| !v.is_empty()).ok_or("`enum` must be a non-empty array")?;
        Node::Literal(values.iter().map(literal).collect())
    } else {
        let kind = match map.get("type") {
            Some(t) => Some(t.as_str().ok_or("`type` must be a single string")?),
            None if map.contains_key("properties") => Some("object"),
            None if map.contains_key("items") => Some("array"),
            None => None,
        };
        match kind {
            None => return Ok(ANY),
            Some("string") => Node::String,
            Some("number") => Node::Number { integer: false },
            Some("integer") => Node::Number { integer: true },
            Some("boolean") => Node::Literal(vec![b"true".to_vec(), b"false".to_vec()]),
            Some("null") => Node::Literal(vec![b"null".to_vec()]),
            Some("array") => Node::Array(match map.get("items") {
                Some(items) => compile(items, nodes)?,
                None => ANY,
            }),
            Some("object") => {
                let required: Vec<&str> = match map.get("required") {
                    Some(r) => r
                        .as_array()
                        .and_then(|r| r.iter().map(Value::as_str).collect())
                        .ok_or("`required` must be an array of strings")?,
                    None => Vec::new(),
                };
                let closed = map.get("additionalProperties") == Some(&Value::Bool(false));
                let props = match map.get("properties") {
                    Some(p) => {
                        let p = p.as_object().ok_or("`properties` must be an object")?;
                        if p.len() > 64 {
                            return Err("at most 64 properties per object are supported".into());
                        }
                        let mut out = Vec::with_capacity(p.len());
                        for (name, schema) in p {
                            out.push((literal(&Value::from(name.as_str())), compile(schema, nodes)?));
                        }
                        Some(out)
                    }
                    None => closed.then(Vec::new),
                };
                let mut mask = 0u64;
                for name in required {
                    let at = map.get("properties").and_then(Value::as_object).and_then(|p| p.keys().position(|k| k == name));
                    mask |= 1 << at.ok_or_else(|| format!("required property `{name}` is not in `properties`"))?;
                }
                Node::Object { props, required: mask }
            }
            Some(other) => return Err(format!("unsupported JSON type `{other}`")),
        }
    };
    nodes.push(node);
    Ok(nodes.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Whether `text` is a whole document under `schema`.
    fn accepts(schema: &Value, text: &str) -> bool {
        let mut g = Grammar::from_schema(schema).unwrap();
        g.push_all(text.as_bytes()) && g.is_complete()
    }

    #[test]
    fn objects_need_their_required_keys_and_only_declared_ones() {
        let s = json!({ "type": "object", "properties": {
            "name": { "type": "string" }, "age": { "type": "integer" }, "tags": { "type": "array", "items": { "enum": ["a", "ab"] } }
        }, "required": ["name", "age"] });
        for ok in [
            r#"{"name":"x","age":3}"#,
            r#"{ "age" : -12 , "name" : "é \n \u00e9" , "tags" : ["ab","a"] }"#,
            "{\n  \"name\": \"\",\n  \"age\": 0,\n  \"tags\": []\n}",
        ] {
            assert!(accepts(&s, ok), "{ok}");
        }
        for bad in [
            r#"{"name":"x"}"#,
            r#"{"name":"x","age":3.5}"#,
            r#"{"name":"x","age":03}"#,
            r#"{"name":"x","age":3,}"#,
            r#"{"name":"x","age":3,"age":4}"#,
            r#"{"name":"x","age":3,"other":1}"#,
            r#"{"name":"x","age":3,"tags":["b"]}"#,
            r#"{"name":"x","age":3} "#,
            r#"{"name":"x","age":3"#,
            "{\"name\":\"a\nb\",\"age\":1}",
        ] {
            assert!(!accepts(&s, bad), "{bad}");
        }
    }

    #[test]
    fn open_values_take_any_json() {
        let mut g = Grammar::any_object();
        assert!(g.push_all(br#"{"a":[1,2.5e-3,true,false,null,{"b":{}},"c"],"d":-0}"#) && g.is_complete());
        assert!(!Grammar::any_object().push_all(b"[1]"));
        let array = json!({ "type": "array" });
        assert!(accepts(&array, "[]") && accepts(&array, r#"[{"x":[[]]}]"#));
        assert!(!accepts(&array, "[1,]") && !accepts(&array, "[tru]"));
    }

    #[test]
    fn scalars_know_when_they_are_complete() {
        assert!(accepts(&json!({ "type": "number" }), "1.5"));
        assert!(!accepts(&json!({ "type": "number" }), "1."));
        assert!(accepts(&json!({ "enum": [1, 12] }), "1"));
        assert!(accepts(&json!({ "enum": [1, 12] }), "12"));
        assert!(!accepts(&json!({ "enum": [1, 12] }), "2"));
        assert!(accepts(&json!({ "const": "yes" }), "\"yes\""));
        assert!(accepts(&json!({ "type": "boolean" }), "false"));
    }

    #[test]
    fn unsupported_schemas_are_refused_by_name() {
        for (schema, word) in [
            (json!({ "anyOf": [] }), "anyOf"),
            (json!({ "type": "string", "maxLength": 3 }), "maxLength"),
            (json!({ "type": ["string", "null"] }), "type"),
            (json!({ "type": "object", "required": ["x"] }), "x"),
            (json!({ "type": "object", "additionalProperties": { "type": "string" } }), "additionalProperties"),
        ] {
            let error = Grammar::from_schema(&schema).unwrap_err();
            assert!(error.contains(word), "{error}");
        }
    }

    #[test]
    fn whitespace_cannot_go_on_forever() {
        assert!(Grammar::any_object().push_all(b"\n\n{"));
        assert!(!Grammar::any_object().push_all(b"\n\n {"));
        let mut inside = b"{".to_vec();
        inside.resize(1 + MAX_SPACE as usize, b' ');
        assert!(Grammar::any_object().push_all(&inside));
        inside.push(b' ');
        assert!(!Grammar::any_object().push_all(&inside));
        let number = json!({ "type": "integer" });
        assert!(accepts(&number, &"1".repeat(MAX_NUMBER as usize)));
        assert!(!accepts(&number, &"1".repeat(MAX_NUMBER as usize + 1)));
    }

    #[test]
    fn the_constraint_waits_for_thinking_and_ends_after_the_document() {
        let tokens: Vec<Vec<u8>> = ["{", "}", "x", "", ""].iter().map(|t| t.as_bytes().to_vec()).collect();
        let mut c = Constraint::new(Grammar::any_object(), Arc::new(tokens), vec![4], Some(3));
        assert!(!c.is_active());
        c.advance(2);
        c.advance(3);
        let allowed = |c: &Constraint| {
            let mut ok = c.filter();
            (0..5).filter(|&id| ok(id)).collect::<Vec<_>>()
        };
        assert_eq!(allowed(&c), [0]);
        c.advance(0);
        assert_eq!(allowed(&c), [1]);
        c.advance(1);
        assert_eq!(allowed(&c), [4]);
        c.advance(4);
        assert!(!c.is_active());
    }
}
