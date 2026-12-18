//! Reader for the GGUF file header.
//!
//! A GGUF file starts with a small header, then a list of metadata key/value
//! pairs, then one descriptor per tensor, then the tensor data itself. Only
//! the parts before the tensor data are read here, so inspecting a 30 GB model
//! takes milliseconds and does not load any weights.
//!
//! Spec: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>
//!
//! GGUF files often come from strangers on the internet, so every length and
//! count in the file is treated as untrusted: nothing is pre-allocated from a
//! count the file claims, strings and array nesting have hard limits, and big
//! arrays (such as the tokenizer vocabulary) are skipped rather than kept.

use std::io::{self, Read};

/// "GGUF" as it appears on disk.
const MAGIC: [u8; 4] = *b"GGUF";

/// Longest string accepted. The largest real strings are embedded tokenizer
/// JSON files, which run to a few MiB.
const MAX_STRING_LEN: u64 = 64 * 1024 * 1024;

/// The spec allows at most 4 dimensions per tensor.
const MAX_TENSOR_DIMS: u32 = 4;

/// Arrays may contain arrays. Real files do not nest deeply; the limit
/// stops a crafted file from overflowing the stack.
const MAX_ARRAY_DEPTH: u32 = 8;

/// Arrays up to this length are kept in memory. Longer ones (vocabularies
/// with 100k+ entries) are read past and only their length is kept.
const MAX_KEPT_ARRAY_LEN: u64 = 256;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("not a GGUF file (magic bytes are {0:02x?}, expected \"GGUF\")")]
    BadMagic([u8; 4]),
    #[error("this looks like a big-endian GGUF file, which is not supported")]
    BigEndian,
    #[error("unsupported GGUF version {0} (supported: 2 and 3)")]
    UnsupportedVersion(u32),
    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),
    #[error("string of {0} bytes exceeds the limit of {MAX_STRING_LEN} bytes")]
    StringTooLong(u64),
    #[error("string is not valid UTF-8")]
    InvalidUtf8,
    #[error("invalid boolean byte {0}")]
    InvalidBool(u8),
    #[error("arrays nested deeper than {MAX_ARRAY_DEPTH} levels")]
    ArrayTooDeep,
    #[error("tensor {name:?} has {dims} dimensions (at most {MAX_TENSOR_DIMS} allowed)")]
    TooManyDims { name: String, dims: u32 },
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// One metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Array),
}

/// An array value. `items` is empty when the array was too long to keep;
/// `len` always holds the real length.
#[derive(Debug, Clone, PartialEq)]
pub struct Array {
    pub elem_type: u32,
    pub len: u64,
    pub items: Vec<Value>,
}

impl Value {
    /// The value as an unsigned integer, if it is a non-negative integer of
    /// any width. Writers are not consistent about integer widths (the spec
    /// says `context_length` is u64, but most files store u32).
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v.into()),
            Value::U16(v) => Some(v.into()),
            Value::U32(v) => Some(v.into()),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    /// The value as JSON. A float that JSON can't hold (NaN, infinity)
    /// and an array whose items were skipped become `null`.
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::Value as J;
        match self {
            Value::U8(v) => J::from(*v),
            Value::I8(v) => J::from(*v),
            Value::U16(v) => J::from(*v),
            Value::I16(v) => J::from(*v),
            Value::U32(v) => J::from(*v),
            Value::I32(v) => J::from(*v),
            Value::U64(v) => J::from(*v),
            Value::I64(v) => J::from(*v),
            // Through the shortest decimal that reads back as the same
            // f32, so 1e-6 stays 1e-6 rather than 9.99999997e-7, as
            // Ollama shows it.
            Value::F32(v) => v
                .to_string()
                .parse::<f64>()
                .ok()
                .and_then(serde_json::Number::from_f64)
                .map_or(J::Null, J::Number),
            Value::F64(v) => serde_json::Number::from_f64(*v).map_or(J::Null, J::Number),
            Value::Bool(v) => J::Bool(*v),
            Value::String(v) => J::String(v.clone()),
            Value::Array(a) if a.items.is_empty() && a.len > 0 => J::Null,
            Value::Array(a) => J::Array(a.items.iter().map(Value::to_json).collect()),
        }
    }
}

/// Describes one tensor. The data itself is not read.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    /// A `ggml_type` value (F32, Q4_K, ...).
    pub ggml_type: u32,
    /// Offset from the start of the tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Number of elements (weights) in the tensor.
    pub fn element_count(&self) -> u64 {
        self.dims.iter().fold(1u64, |acc, &d| acc.saturating_mul(d))
    }
}

/// Everything in a GGUF file before the tensor data.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    /// Metadata in file order. Keys are unique in valid files.
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufHeader {
    /// Reads the header, metadata and tensor descriptors from `reader`,
    /// which must be positioned at the start of the file.
    pub fn read<R: Read>(reader: R) -> Result<Self> {
        let mut r = Reader { inner: reader };

        let magic = r.bytes4()?;
        if magic != MAGIC {
            return Err(GgufError::BadMagic(magic));
        }

        let version = r.u32()?;
        // A big-endian file read as little-endian has its version in the
        // high byte (3 becomes 0x03000000).
        if version > 3 && (1..=3).contains(&version.swap_bytes()) {
            return Err(GgufError::BigEndian);
        }
        // Version 1 used 32-bit lengths everywhere; it predates almost every
        // file in circulation, so it is rejected instead of supported.
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;

        // Counts come from the file, so no `with_capacity`: a corrupt count
        // ends in an EOF error rather than a huge allocation.
        let mut metadata = Vec::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let value_type = r.u32()?;
            let value = r.value(value_type, 0)?;
            metadata.push((key, value));
        }

        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()?;
            if n_dims > MAX_TENSOR_DIMS {
                return Err(GgufError::TooManyDims { name, dims: n_dims });
            }
            let dims = (0..n_dims).map(|_| r.u64()).collect::<Result<_>>()?;
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        Ok(GgufHeader {
            version,
            metadata,
            tensors,
        })
    }

    /// Looks up a metadata value by key.
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// The metadata as JSON, keyed as in the file, which is also how
    /// Ollama's `/api/show` reports it as `model_info`. Arrays too long to
    /// keep (such as the tokenizer vocabulary) become `null`, as they do
    /// there.
    pub fn model_info(&self) -> serde_json::Map<String, serde_json::Value> {
        self.metadata
            .iter()
            .map(|(key, value)| (key.clone(), value.to_json()))
            .collect()
    }

    /// Total number of weights across all tensors.
    pub fn parameter_count(&self) -> u64 {
        self.tensors
            .iter()
            .fold(0u64, |acc, t| acc.saturating_add(t.element_count()))
    }
}

/// Little-endian primitive reader on top of any `Read`.
struct Reader<R> {
    inner: R,
}

impl<R: Read> Reader<R> {
    fn bytes4(&mut self) -> Result<[u8; 4]> {
        let mut buf = [0; 4];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn bytes8(&mut self) -> Result<[u8; 8]> {
        let mut buf = [0; 8];
        self.inner.read_exact(&mut buf)?;
        Ok(buf)
    }

    fn u8(&mut self) -> Result<u8> {
        let mut buf = [0; 1];
        self.inner.read_exact(&mut buf)?;
        Ok(buf[0])
    }

    fn u16(&mut self) -> Result<u16> {
        let mut buf = [0; 2];
        self.inner.read_exact(&mut buf)?;
        Ok(u16::from_le_bytes(buf))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes4()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes8()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING_LEN {
            return Err(GgufError::StringTooLong(len));
        }
        // `take` + `read_to_end` grows the buffer only as bytes actually
        // arrive, so a lying length cannot force a big allocation up front.
        let mut buf = Vec::new();
        (&mut self.inner).take(len).read_to_end(&mut buf)?;
        if buf.len() as u64 != len {
            return Err(io::Error::from(io::ErrorKind::UnexpectedEof).into());
        }
        String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
    }

    fn value(&mut self, value_type: u32, depth: u32) -> Result<Value> {
        Ok(match value_type {
            0 => Value::U8(self.u8()?),
            1 => Value::I8(self.u8()? as i8),
            2 => Value::U16(self.u16()?),
            3 => Value::I16(self.u16()? as i16),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.bytes4()?)),
            7 => match self.u8()? {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                b => return Err(GgufError::InvalidBool(b)),
            },
            8 => Value::String(self.string()?),
            9 => Value::Array(self.array(depth)?),
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.bytes8()?)),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }

    fn array(&mut self, depth: u32) -> Result<Array> {
        if depth >= MAX_ARRAY_DEPTH {
            return Err(GgufError::ArrayTooDeep);
        }
        let elem_type = self.u32()?;
        let len = self.u64()?;
        let keep = len <= MAX_KEPT_ARRAY_LEN;
        let mut items = Vec::new();
        for _ in 0..len {
            // Elements must still be parsed to find where the array ends,
            // since strings and nested arrays have variable size.
            let item = self.value(elem_type, depth + 1)?;
            if keep {
                items.push(item);
            }
        }
        Ok(Array {
            elem_type,
            len,
            items,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Builds GGUF bytes in memory for tests.
    #[derive(Default)]
    pub struct Builder {
        kvs: Vec<u8>,
        kv_count: u64,
        tensors: Vec<u8>,
        tensor_count: u64,
    }

    pub fn put_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }

    impl Builder {
        pub fn raw_kv(mut self, key: &str, value_type: u32, value: &[u8]) -> Self {
            put_str(&mut self.kvs, key);
            self.kvs.extend(value_type.to_le_bytes());
            self.kvs.extend(value);
            self.kv_count += 1;
            self
        }

        pub fn str_kv(self, key: &str, value: &str) -> Self {
            let mut v = Vec::new();
            put_str(&mut v, value);
            self.raw_kv(key, 8, &v)
        }

        pub fn u32_kv(self, key: &str, value: u32) -> Self {
            self.raw_kv(key, 4, &value.to_le_bytes())
        }

        pub fn tensor(mut self, name: &str, dims: &[u64], ggml_type: u32) -> Self {
            put_str(&mut self.tensors, name);
            self.tensors.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                self.tensors.extend(d.to_le_bytes());
            }
            self.tensors.extend(ggml_type.to_le_bytes());
            self.tensors.extend(0u64.to_le_bytes());
            self.tensor_count += 1;
            self
        }

        pub fn build(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend(MAGIC);
            out.extend(3u32.to_le_bytes());
            out.extend(self.tensor_count.to_le_bytes());
            out.extend(self.kv_count.to_le_bytes());
            out.extend(self.kvs);
            out.extend(self.tensors);
            out
        }
    }

    fn parse(bytes: &[u8]) -> Result<GgufHeader> {
        GgufHeader::read(bytes)
    }

    #[test]
    fn reads_metadata_and_tensors() {
        let bytes = Builder::default()
            .str_kv("general.architecture", "llama")
            .u32_kv("llama.context_length", 8192)
            .raw_kv("general.flag", 7, &[1])
            .tensor("token_embd.weight", &[4096, 32000], 12)
            .tensor("output_norm.weight", &[4096], 0)
            .build();

        let h = parse(&bytes).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(
            h.get("general.architecture").unwrap().as_str(),
            Some("llama")
        );
        assert_eq!(h.get("llama.context_length").unwrap().as_u64(), Some(8192));
        assert_eq!(h.get("general.flag"), Some(&Value::Bool(true)));
        assert_eq!(h.tensors.len(), 2);
        assert_eq!(h.tensors[0].dims, vec![4096, 32000]);
        assert_eq!(h.tensors[0].ggml_type, 12);
        assert_eq!(h.parameter_count(), 4096 * 32000 + 4096);
    }

    #[test]
    fn keeps_short_arrays_and_skips_long_ones() {
        let mut short = Vec::new();
        short.extend(8u32.to_le_bytes()); // element type: string
        short.extend(2u64.to_le_bytes());
        put_str(&mut short, "en");
        put_str(&mut short, "de");

        let mut long = Vec::new();
        long.extend(5u32.to_le_bytes()); // element type: i32
        long.extend(1000u64.to_le_bytes());
        for i in 0..1000i32 {
            long.extend(i.to_le_bytes());
        }

        let bytes = Builder::default()
            .raw_kv("general.languages", 9, &short)
            .raw_kv("tokenizer.ggml.token_type", 9, &long)
            .str_kv("after", "still parsed")
            .build();

        let h = parse(&bytes).unwrap();
        let Some(Value::Array(langs)) = h.get("general.languages") else {
            panic!()
        };
        assert_eq!(
            langs.items,
            vec![Value::String("en".into()), Value::String("de".into())]
        );
        let Some(Value::Array(types)) = h.get("tokenizer.ggml.token_type") else {
            panic!()
        };
        assert_eq!(types.len, 1000);
        assert!(types.items.is_empty());
        assert_eq!(h.get("after").unwrap().as_str(), Some("still parsed"));
    }

    #[test]
    fn metadata_converts_to_json_like_ollama_shows_it() {
        let mut short = Vec::new();
        short.extend(5u32.to_le_bytes()); // element type: i32
        short.extend(2u64.to_le_bytes());
        short.extend(8i32.to_le_bytes());
        short.extend(4i32.to_le_bytes());

        let mut long = Vec::new();
        long.extend(5u32.to_le_bytes());
        long.extend(1000u64.to_le_bytes());
        for i in 0..1000i32 {
            long.extend(i.to_le_bytes());
        }

        let bytes = Builder::default()
            .str_kv("general.architecture", "gemma4")
            .u32_kv("gemma4.block_count", 48)
            .raw_kv("gemma4.attention.head_count_kv", 9, &short)
            .raw_kv("tokenizer.ggml.token_type", 9, &long)
            .raw_kv("gemma4.rope.freq_base", 6, &10000f32.to_le_bytes())
            .raw_kv(
                "gemma4.attention.layer_norm_rms_epsilon",
                6,
                &1e-6f32.to_le_bytes(),
            )
            .raw_kv("gemma4.bad_float", 6, &f32::NAN.to_le_bytes())
            .build();

        let info = parse(&bytes).unwrap().model_info();
        assert_eq!(info["general.architecture"], "gemma4");
        assert_eq!(info["gemma4.block_count"], 48);
        assert_eq!(
            info["gemma4.attention.head_count_kv"],
            serde_json::json!([8, 4])
        );
        // Skipped, as /api/show leaves out the vocabulary.
        assert!(info["tokenizer.ggml.token_type"].is_null());
        assert_eq!(info["gemma4.rope.freq_base"], 10000.0);
        assert_eq!(info["gemma4.attention.layer_norm_rms_epsilon"], 1e-6);
        assert!(info["gemma4.bad_float"].is_null());
    }

    #[test]
    fn rejects_bad_magic() {
        let err = parse(b"GGML\x03\0\0\0").unwrap_err();
        assert!(matches!(err, GgufError::BadMagic(_)));
    }

    #[test]
    fn detects_big_endian() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(3u32.to_be_bytes());
        assert!(matches!(parse(&bytes).unwrap_err(), GgufError::BigEndian));
    }

    #[test]
    fn rejects_version_1() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(1u32.to_le_bytes());
        assert!(matches!(
            parse(&bytes).unwrap_err(),
            GgufError::UnsupportedVersion(1)
        ));
    }

    #[test]
    fn truncated_file_is_an_io_error() {
        let bytes = Builder::default().str_kv("general.name", "x").build();
        let err = parse(&bytes[..bytes.len() - 1]).unwrap_err();
        assert!(matches!(err, GgufError::Io(_)));
    }

    #[test]
    fn huge_string_length_is_rejected_without_allocating() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes()); // tensors
        bytes.extend(1u64.to_le_bytes()); // kvs
        bytes.extend(u64::MAX.to_le_bytes()); // key length
        assert!(matches!(
            parse(&bytes).unwrap_err(),
            GgufError::StringTooLong(_)
        ));
    }

    #[test]
    fn huge_kv_count_hits_eof_instead_of_allocating() {
        let mut bytes = MAGIC.to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(u64::MAX.to_le_bytes());
        assert!(matches!(parse(&bytes).unwrap_err(), GgufError::Io(_)));
    }

    #[test]
    fn deeply_nested_arrays_are_rejected() {
        let mut value = Vec::new();
        for _ in 0..=MAX_ARRAY_DEPTH {
            value.extend(9u32.to_le_bytes()); // element type: array
            value.extend(1u64.to_le_bytes());
        }
        let bytes = Builder::default().raw_kv("nested", 9, &value).build();
        assert!(matches!(
            parse(&bytes).unwrap_err(),
            GgufError::ArrayTooDeep
        ));
    }

    #[test]
    fn too_many_dims_is_rejected() {
        let bytes = Builder::default().tensor("t", &[1, 1, 1, 1, 1], 0).build();
        assert!(matches!(
            parse(&bytes).unwrap_err(),
            GgufError::TooManyDims { .. }
        ));
    }
}
