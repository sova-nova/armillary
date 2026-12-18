//! Estimates how much memory a model needs at a given context size,
//! before loading it.
//!
//! Ollama runs GGUF models through llama.cpp's `llama-server`, so these
//! formulas follow llama.cpp (pinned at b13085 in Ollama 0.40.22):
//!
//! - Contexts are padded up to a multiple of 256, and Ollama asks for
//!   `num_ctx × parallel` so each parallel slot gets a full `num_ctx`.
//! - Full-attention layers store K and V for every token of every slot.
//! - Sliding-window layers store only `window + batch` tokens, padded to
//!   256 (`llama-kv-cache-iswa.cpp`).
//! - Recurrent layers (Mamba-style state in hybrid models such as qwen35)
//!   keep a fixed f32 state per slot that does not grow with context.
//! - Layers that reuse another layer's cache (Gemma's `shared_kv_layers`)
//!   store nothing.
//!
//! The compute buffer (llama.cpp's scratch memory for one batch) has no
//! formula: llama.cpp measures it at load time. It is given here as an
//! allowance and labelled as one.
//!
//! Metadata is read from `/api/show`'s `model_info`, which uses the GGUF
//! key names. When a model needs a key this module does not have, or uses
//! a cache layout it does not model, it refuses instead of guessing.

use serde_json::{Map, Value};
use thiserror::Error;

use crate::hardware::{self, GpuMemory};
use crate::ollama::{Client, OllamaError, RunningModel};

const GIB: u64 = 1 << 30;
const MIB: u64 = 1 << 20;

/// llama.cpp's `--fit` keeps this much of each GPU free, and Ollama uses
/// it the same way, so "fits" means fits with this much to spare.
pub const HEADROOM: u64 = GIB;

/// The KV cache element type (`OLLAMA_KV_CACHE_TYPE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheType {
    F16,
    Q8_0,
    Q4_0,
}

impl CacheType {
    pub const ALL: [CacheType; 3] = [CacheType::F16, CacheType::Q8_0, CacheType::Q4_0];

    pub fn name(self) -> &'static str {
        match self {
            CacheType::F16 => "f16",
            CacheType::Q8_0 => "q8_0",
            CacheType::Q4_0 => "q4_0",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        CacheType::ALL
            .into_iter()
            .find(|t| t.name().eq_ignore_ascii_case(name))
    }

    /// Bytes for `n` elements, as ggml stores them: q8_0 packs 32 values
    /// into 34 bytes, q4_0 into 18.
    fn bytes(self, elements: u64) -> u64 {
        match self {
            CacheType::F16 => elements * 2,
            CacheType::Q8_0 => elements.div_ceil(32) * 34,
            CacheType::Q4_0 => elements.div_ceil(32) * 18,
        }
    }
}

/// What the user is planning to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Settings {
    pub num_ctx: u64,
    pub cache_type: CacheType,
    /// `OLLAMA_NUM_PARALLEL`; Ollama's default is 1.
    pub parallel: u64,
}

/// Memory a model needs, split the way the UI shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Estimate {
    pub weights: u64,
    pub kv_cache: u64,
    pub recurrent_state: u64,
    pub compute_allowance: u64,
    /// The context per slot after clamping to the trained length and
    /// padding, which is what llama.cpp actually allocates.
    pub context: u64,
    /// The model's trained context length.
    pub trained_context: u64,
    pub layers: LayerCounts,
}

impl Estimate {
    pub fn total(&self) -> u64 {
        self.weights + self.kv_cache + self.recurrent_state + self.compute_allowance
    }
}

/// How many layers of each kind the model has, for explaining the result.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayerCounts {
    pub full_attention: u32,
    pub sliding_window: u32,
    pub recurrent: u32,
    /// Layers that reuse another layer's cache.
    pub shared: u32,
    /// The sliding window in tokens, when there is one.
    pub window: Option<u64>,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum EstimateError {
    #[error("the model's metadata has no `{0}`")]
    Missing(String),
    #[error("`{key}` has an unexpected value")]
    Invalid { key: String },
    #[error("{0}")]
    Unsupported(String),
}

/// Where a fit check lands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// Everything fits on the GPU with headroom to spare.
    Gpu,
    /// This many bytes would run from system RAM on the CPU.
    Spills(u64),
    /// More than GPU and RAM together can hold.
    DoesNotFit,
}

/// `gpu_free` is GPU memory available to models (total minus what the
/// desktop and other apps use); `ram_free` is RAM available.
pub fn fit(total: u64, gpu_free: u64, ram_free: u64) -> Fit {
    let gpu_room = gpu_free.saturating_sub(HEADROOM);
    if total <= gpu_room {
        Fit::Gpu
    } else if total - gpu_room <= ram_free {
        Fit::Spills(total - gpu_room)
    } else {
        Fit::DoesNotFit
    }
}

/// The context Ollama gives a model when nothing sets `num_ctx`: it
/// depends on total VRAM since Ollama 0.40 (`server/routes.go`).
pub fn ollama_default_context(total_vram: u64) -> u64 {
    match total_vram {
        v if v >= 47 * GIB => 262_144,
        v if v >= 23 * GIB => 32_768,
        _ => 4096,
    }
}

/// Everything needed to answer "will this model fit?".
#[derive(Debug, Clone)]
pub struct Check {
    pub model: String,
    pub architecture: String,
    pub estimate: Estimate,
    /// The model's own `num_ctx`, from its Modelfile, if it sets one.
    pub modelfile_context: Option<u64>,
    /// Ollama's default when neither the model nor the request sets one.
    pub server_default_context: u64,
    /// The first GPU, when Armillary can read one.
    pub gpu: Option<GpuMemory>,
    /// GPU memory models could use if this were the only one loaded:
    /// total minus what the desktop and other apps use.
    pub gpu_for_models: u64,
    pub ram_available: u64,
    pub fit: Fit,
    /// The model as Ollama runs it now, if it is loaded.
    pub loaded: Option<RunningModel>,
    model_info: Map<String, Value>,
}

impl Check {
    /// The same model under other settings, for "what if" comparisons.
    /// Cannot fail where the first estimate succeeded, except on contexts
    /// or parallel counts that overflow.
    pub fn estimate_with(&self, settings: Settings) -> Result<Estimate, EstimateError> {
        estimate(&self.model_info, self.estimate.weights, settings)
    }

    /// Whether `ollama ps` under-reports this model: Ollama 0.40 keeps one
    /// KV buffer per device, so a sliding-window model's second cache
    /// replaces the first in its total.
    pub fn ollama_undercounts(&self) -> bool {
        let l = &self.estimate.layers;
        l.sliding_window > 0 && l.full_attention > 0
    }
}

#[derive(Debug, Error)]
pub enum CheckError {
    #[error(transparent)]
    Ollama(#[from] OllamaError),
    #[error("no installed model is called {0}")]
    NotInstalled(String),
    #[error("cannot estimate {model}: {source}")]
    Estimate {
        model: String,
        source: EstimateError,
    },
}

/// Gathers metadata, size and current memory use, then estimates.
/// `num_ctx` of `None` means "what Ollama would use by default".
pub async fn check(
    client: &Client,
    model: &str,
    num_ctx: Option<u64>,
    cache_type: CacheType,
    parallel: u64,
) -> Result<Check, CheckError> {
    let (installed, running, show, gpus) = tokio::join!(
        client.local_models(),
        client.running_models(),
        client.show(model),
        hardware::gpus(),
    );
    let installed = installed?;
    let running = running?;
    let show = show?;
    // Ollama accepts names without ":latest"; /api/tags always has the tag.
    let wanted = if model.contains(':') {
        model.to_owned()
    } else {
        format!("{model}:latest")
    };
    let entry = installed
        .iter()
        .find(|m| m.name == wanted || m.name == model)
        .ok_or_else(|| CheckError::NotInstalled(model.to_owned()))?;
    let modelfile_context = show.parameter("num_ctx").and_then(|v| v.parse().ok());
    let input = Input {
        model: entry.name.clone(),
        model_info: show.model_info,
        weights: entry.size,
        modelfile_context,
    };
    finish(input, running, gpus, num_ctx, cache_type, parallel)
}

/// Like [`check`], for a model that isn't installed yet: `model_info` is
/// its GGUF metadata ([`crate::gguf::GgufHeader::model_info`]) and
/// `weights` the size of its files. Without a server, memory in use by
/// loaded models can't be known, so the estimate assumes none are.
pub async fn check_gguf(
    client: Option<&Client>,
    name: &str,
    model_info: Map<String, Value>,
    weights: u64,
    num_ctx: Option<u64>,
    cache_type: CacheType,
    parallel: u64,
) -> Result<Check, CheckError> {
    let running = match client {
        Some(client) => client.running_models().await.unwrap_or_default(),
        None => Vec::new(),
    };
    let input = Input {
        model: name.to_owned(),
        model_info,
        weights,
        modelfile_context: None,
    };
    finish(
        input,
        running,
        hardware::gpus().await,
        num_ctx,
        cache_type,
        parallel,
    )
}

/// What [`finish`] needs to know about the model itself.
struct Input {
    model: String,
    model_info: Map<String, Value>,
    weights: u64,
    modelfile_context: Option<u64>,
}

fn finish(
    input: Input,
    running: Vec<RunningModel>,
    gpus: Vec<GpuMemory>,
    num_ctx: Option<u64>,
    cache_type: CacheType,
    parallel: u64,
) -> Result<Check, CheckError> {
    let gpu = gpus.into_iter().next();
    let total_vram = gpu.as_ref().map_or(0, |g| g.total);
    let in_models: u64 = running.iter().map(|m| m.size_vram.min(m.size)).sum();
    let gpu_for_models = gpu.as_ref().map_or(0, |g| {
        g.total.saturating_sub(g.used.saturating_sub(in_models))
    });
    let ram_available = hardware::ram().map_or(0, |r| r.available)
        + running
            .iter()
            .map(|m| m.size.saturating_sub(m.size_vram))
            .sum::<u64>();

    let server_default_context = ollama_default_context(total_vram);
    let settings = Settings {
        num_ctx: num_ctx
            .or(input.modelfile_context)
            .unwrap_or(server_default_context),
        cache_type,
        parallel,
    };
    let estimate = estimate(&input.model_info, input.weights, settings).map_err(|source| {
        CheckError::Estimate {
            model: input.model.clone(),
            source,
        }
    })?;
    let fit = fit(estimate.total(), gpu_for_models, ram_available);
    let architecture = input
        .model_info
        .get("general.architecture")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let loaded = running.into_iter().find(|m| m.name == input.model);

    Ok(Check {
        model: input.model,
        architecture,
        estimate,
        modelfile_context: input.modelfile_context,
        server_default_context,
        gpu,
        gpu_for_models,
        ram_available,
        fit,
        loaded,
        model_info: input.model_info,
    })
}

/// Estimates memory for a model. `weights` is the model's size on disk
/// (`/api/tags`), which is what llama.cpp loads.
pub fn estimate(
    model_info: &Map<String, Value>,
    weights: u64,
    settings: Settings,
) -> Result<Estimate, EstimateError> {
    let meta = Meta::new(model_info)?;
    let parallel = settings.parallel.max(1);
    let trained_context = meta.uint("context_length")?;

    // Ollama clamps num_ctx to the trained length, then passes
    // num_ctx × parallel; llama.cpp pads the total and each slot to 256.
    let num_ctx = settings.num_ctx.clamp(1, trained_context);
    let total_ctx = pad256(num_ctx * parallel);
    let context = pad256(total_ctx / parallel);
    let batch = micro_batch(num_ctx * parallel);

    let layout = meta.layout()?;
    let mut kv_cache = 0;
    let mut recurrent_state = 0;
    let mut layers = LayerCounts {
        window: layout.window,
        ..LayerCounts::default()
    };

    for layer in 0..layout.attention_layers {
        let kind = layout.kinds[layer as usize];
        let cells = match kind {
            Kind::Recurrent => {
                layers.recurrent += 1;
                recurrent_state += 4 * layout.recurrent_floats * parallel;
                continue;
            }
            Kind::Shared => {
                layers.shared += 1;
                continue;
            }
            Kind::Full => {
                layers.full_attention += 1;
                context
            }
            Kind::Sliding => {
                layers.sliding_window += 1;
                let window = layout.window.unwrap_or(0);
                pad256(context.min(window + batch))
            }
        };
        let sliding = kind == Kind::Sliding;
        let kv_heads = meta
            .per_layer("attention.head_count_kv", layer, layout.attention_layers)?
            .unwrap_or(
                meta.per_layer("attention.head_count", layer, layout.attention_layers)?
                    .unwrap_or(0),
            );
        let (k_len, v_len) = meta.head_dims(sliding)?;
        let per_cell = settings.cache_type.bytes(kv_heads * k_len)
            + settings.cache_type.bytes(kv_heads * v_len);
        kv_cache += per_cell * cells * parallel;
    }

    Ok(Estimate {
        weights,
        kv_cache,
        recurrent_state,
        compute_allowance: compute_allowance(batch),
        context,
        trained_context,
        layers,
    })
}

/// Ollama's batch size for a total context (`server/sched.go`
/// `generationBatchForContext`), capped at the context as llama.cpp does.
/// Ollama only raises it when memory allows; this assumes it does.
fn micro_batch(total_ctx: u64) -> u64 {
    let batch = match total_ctx {
        c if c > 32768 => 2048,
        c if c > 4096 => 1024,
        _ => 512,
    };
    batch.min(total_ctx)
}

/// llama.cpp measures its compute buffer at load time, so this is an
/// allowance, not a formula. Measured with llama.cpp b13085: 116 MiB for
/// qwen35 9B at batch 512; 275 to 323 MiB for gemma4 12B and qwen35 9B at
/// batch 1024; 1034 MiB for gemma4 at batch 2048 and 131K context. The
/// allowance rounds those up.
fn compute_allowance(batch: u64) -> u64 {
    match batch {
        b if b >= 2048 => 1280 * MIB,
        b if b >= 1024 => 512 * MIB,
        _ => 256 * MIB,
    }
}

fn pad256(n: u64) -> u64 {
    n.div_ceil(256) * 256
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Full,
    Sliding,
    Recurrent,
    Shared,
}

struct Layout {
    /// Layers in the main model, excluding speculative (MTP) blocks.
    attention_layers: u32,
    kinds: Vec<Kind>,
    window: Option<u64>,
    /// f32 values of recurrent state per layer and slot.
    recurrent_floats: u64,
}

/// SWA patterns llama.cpp hardcodes for architectures whose GGUF files
/// leave `sliding_window_pattern` out: every Nth layer is full attention.
/// `true` means the full layer comes first in each group.
const DEFAULT_SWA_PATTERNS: &[(&str, u32, bool)] = &[
    ("gemma2", 2, false),
    ("gemma3", 6, false),
    ("gemma3n", 5, false),
    ("gemma-embedding", 6, false),
    ("cohere2", 4, false),
    ("exaone4", 4, false),
    ("olmo2", 4, false),
    ("llama4", 4, false),
    ("gpt-oss", 2, false),
];

/// Hybrid architectures whose recurrent layers use Mamba's state formula
/// and are listed in `attention.recurrent_layers` or follow
/// `full_attention_interval`.
const HYBRID_DELTA_NET: &[&str] = &["qwen3next", "qwen35", "qwen35moe"];

struct Meta<'a> {
    arch: &'a str,
    info: &'a Map<String, Value>,
}

impl<'a> Meta<'a> {
    fn new(info: &'a Map<String, Value>) -> Result<Self, EstimateError> {
        let arch = info
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| EstimateError::Missing("general.architecture".into()))?;
        Ok(Meta { arch, info })
    }

    fn key(&self, suffix: &str) -> String {
        format!("{}.{}", self.arch, suffix)
    }

    fn get(&self, suffix: &str) -> Option<&Value> {
        self.info.get(&self.key(suffix))
    }

    fn uint(&self, suffix: &str) -> Result<u64, EstimateError> {
        self.opt_uint(suffix)?
            .ok_or_else(|| EstimateError::Missing(self.key(suffix)))
    }

    fn opt_uint(&self, suffix: &str) -> Result<Option<u64>, EstimateError> {
        match self.get(suffix) {
            None => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or_else(|| EstimateError::Invalid {
                key: self.key(suffix),
            }),
        }
    }

    /// A value that is either one number for every layer or an array with
    /// one entry per layer.
    fn per_layer(
        &self,
        suffix: &str,
        layer: u32,
        layers: u32,
    ) -> Result<Option<u64>, EstimateError> {
        let invalid = || EstimateError::Invalid {
            key: self.key(suffix),
        };
        match self.get(suffix) {
            None => Ok(None),
            Some(Value::Array(items)) => {
                if items.len() < layers as usize {
                    return Err(invalid());
                }
                items[layer as usize].as_u64().map(Some).ok_or_else(invalid)
            }
            Some(v) => v.as_u64().map(Some).ok_or_else(invalid),
        }
    }

    fn bools(&self, suffix: &str, layers: u32) -> Result<Option<Vec<bool>>, EstimateError> {
        let invalid = || EstimateError::Invalid {
            key: self.key(suffix),
        };
        match self.get(suffix) {
            None => Ok(None),
            Some(Value::Array(items)) if items.len() >= layers as usize => items
                .iter()
                .take(layers as usize)
                .map(|v| v.as_bool().ok_or_else(invalid))
                .collect::<Result<_, _>>()
                .map(Some),
            Some(_) => Err(invalid()),
        }
    }

    /// K and V widths per head. llama.cpp falls back to
    /// `embedding_length / head_count` when the lengths are absent.
    fn head_dims(&self, sliding: bool) -> Result<(u64, u64), EstimateError> {
        let fallback = || -> Result<u64, EstimateError> {
            let embd = self.uint("embedding_length")?;
            let heads = match self.get("attention.head_count") {
                Some(Value::Array(items)) => items.iter().filter_map(Value::as_u64).max(),
                Some(v) => v.as_u64(),
                None => None,
            }
            .filter(|&h| h > 0)
            .ok_or_else(|| EstimateError::Missing(self.key("attention.head_count")))?;
            Ok(embd / heads)
        };
        let k = match self.opt_uint("attention.key_length")? {
            Some(k) => k,
            None => fallback()?,
        };
        let v = self.opt_uint("attention.value_length")?.unwrap_or(k);
        if sliding {
            let k_swa = self.opt_uint("attention.key_length_swa")?.unwrap_or(k);
            let v_swa = self.opt_uint("attention.value_length_swa")?.unwrap_or(v);
            return Ok((k_swa, v_swa));
        }
        Ok((k, v))
    }

    fn layout(&self) -> Result<Layout, EstimateError> {
        if self.get("attention.kv_lora_rank").is_some() {
            return Err(EstimateError::Unsupported(format!(
                "{} compresses its cache (multi-head latent attention), which Armillary does not estimate yet",
                self.arch
            )));
        }
        let all_layers =
            u32::try_from(self.uint("block_count")?).map_err(|_| EstimateError::Invalid {
                key: self.key("block_count"),
            })?;
        if all_layers == 0 || all_layers > 4096 {
            return Err(EstimateError::Invalid {
                key: self.key("block_count"),
            });
        }
        let nextn = self.opt_uint("nextn_predict_layers")?.unwrap_or(0) as u32;
        let layers = all_layers.saturating_sub(nextn);

        let hybrid = HYBRID_DELTA_NET.contains(&self.arch);
        if !hybrid && self.get("ssm.state_size").is_some() {
            return Err(EstimateError::Unsupported(format!(
                "{} keeps recurrent state in a layout Armillary does not estimate yet",
                self.arch
            )));
        }

        let mut kinds = vec![Kind::Full; layers as usize];
        let mut window = None;
        let mut recurrent_floats = 0;

        if hybrid {
            let recurrent = match self.bools("attention.recurrent_layers", layers)? {
                Some(flags) => flags,
                None => {
                    let interval = self
                        .opt_uint("full_attention_interval")?
                        .unwrap_or(4)
                        .max(1);
                    (0..layers as u64)
                        .map(|i| (i + 1) % interval != 0)
                        .collect()
                }
            };
            for (kind, recurrent) in kinds.iter_mut().zip(recurrent) {
                if recurrent {
                    *kind = Kind::Recurrent;
                }
            }
            let d_conv = self.uint("ssm.conv_kernel")?;
            let d_inner = self.uint("ssm.inner_size")?;
            let d_state = self.uint("ssm.state_size")?;
            let n_group = self.uint("ssm.group_count")?;
            // llama_hparams::n_embd_r() + n_embd_s(), Mamba's default path.
            let conv = d_conv.saturating_sub(1) * (d_inner + 2 * n_group * d_state);
            recurrent_floats = conv + d_state * d_inner;
        }

        if let Some(w) = self
            .opt_uint("attention.sliding_window")?
            .filter(|&w| w > 0)
        {
            let sliding = match self.get("attention.sliding_window_pattern") {
                Some(Value::Array(_)) => self
                    .bools("attention.sliding_window_pattern", layers)?
                    .unwrap_or_default(),
                Some(v) => {
                    let n = v.as_u64().ok_or_else(|| EstimateError::Invalid {
                        key: self.key("attention.sliding_window_pattern"),
                    })? as u32;
                    swa_pattern(layers, n, false)
                }
                None => match DEFAULT_SWA_PATTERNS
                    .iter()
                    .find(|(arch, ..)| *arch == self.arch)
                {
                    Some(&(_, n, dense_first)) => swa_pattern(layers, n, dense_first),
                    None => {
                        return Err(EstimateError::Missing(
                            self.key("attention.sliding_window_pattern"),
                        ));
                    }
                },
            };
            for (kind, sliding) in kinds.iter_mut().zip(sliding) {
                if sliding && *kind == Kind::Full {
                    *kind = Kind::Sliding;
                }
            }
            window = Some(w);
        }

        // The last `shared_kv_layers` layers reuse earlier layers' caches.
        let shared = self.opt_uint("attention.shared_kv_layers")?.unwrap_or(0) as usize;
        for kind in kinds.iter_mut().rev().take(shared) {
            *kind = Kind::Shared;
        }

        Ok(Layout {
            attention_layers: layers,
            kinds,
            window,
            recurrent_floats,
        })
    }
}

/// llama_hparams::set_swa_pattern: in each group of `n` layers, all but
/// one use the sliding window. `n == 0` means every layer does.
fn swa_pattern(layers: u32, n: u32, dense_first: bool) -> Vec<bool> {
    (0..layers)
        .map(|il| {
            n == 0
                || if dense_first {
                    il % n != 0
                } else {
                    il % n < n - 1
                }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Map<String, Value> {
        let path = format!(
            "{}/tests/fixtures/{name}-model-info.json",
            env!("CARGO_MANIFEST_DIR")
        );
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    fn settings(num_ctx: u64) -> Settings {
        Settings {
            num_ctx,
            cache_type: CacheType::F16,
            parallel: 1,
        }
    }

    #[test]
    fn bytes_per_element_match_ggml() {
        assert_eq!(CacheType::F16.bytes(64), 128);
        assert_eq!(CacheType::Q8_0.bytes(64), 68);
        assert_eq!(CacheType::Q4_0.bytes(64), 36);
    }

    #[test]
    fn plain_transformer() {
        // A Llama-3-8B-shaped model: 32 layers, 8 KV heads of 128.
        let info: Map<String, Value> = serde_json::from_value(serde_json::json!({
            "general.architecture": "llama",
            "llama.block_count": 32,
            "llama.context_length": 131072,
            "llama.embedding_length": 4096,
            "llama.attention.head_count": 32,
            "llama.attention.head_count_kv": 8,
        }))
        .unwrap();
        let e = estimate(&info, 5 * GIB, settings(8192)).unwrap();
        // 2 (K+V) × 32 layers × 8192 × 8 heads × 128 × 2 bytes = 1 GiB.
        assert_eq!(e.kv_cache, GIB);
        assert_eq!(e.layers.full_attention, 32);

        // q8_0 at 34/32 bytes; two slots double it.
        let q8 = estimate(
            &info,
            0,
            Settings {
                cache_type: CacheType::Q8_0,
                parallel: 2,
                ..settings(8192)
            },
        )
        .unwrap();
        assert_eq!(q8.kv_cache, GIB * 2 * 34 / 64);
    }

    #[tokio::test]
    async fn checks_a_gguf_file_before_it_is_installed() {
        let info = fixture("gemma4");
        let check = check_gguf(
            None,
            "new:latest",
            info.clone(),
            7 * GIB,
            None,
            CacheType::F16,
            1,
        )
        .await
        .unwrap();
        // Without a Modelfile, Ollama's default for this GPU applies.
        assert_eq!(check.estimate.context, check.server_default_context);
        assert_eq!(check.modelfile_context, None);
        assert_eq!(check.architecture, "gemma4");
        assert!(check.loaded.is_none());
        let direct = estimate(&info, 7 * GIB, settings(check.server_default_context)).unwrap();
        assert_eq!(check.estimate.total(), direct.total());

        let at_32k = check_gguf(
            None,
            "new:latest",
            info,
            7 * GIB,
            Some(32768),
            CacheType::F16,
            1,
        )
        .await
        .unwrap();
        assert_eq!(at_32k.estimate.context, 32768);
    }

    #[test]
    fn context_is_clamped_and_padded() {
        let info = fixture("gemma4");
        assert_eq!(estimate(&info, 0, settings(1000)).unwrap().context, 1024);
        assert_eq!(
            estimate(&info, 0, settings(10_000_000)).unwrap().context,
            262_144
        );
    }

    #[test]
    fn gemma4_stores_only_the_window_on_sliding_layers() {
        let info = fixture("gemma4");
        let e = estimate(&info, 0, settings(32768)).unwrap();
        assert_eq!(e.layers.sliding_window, 40);
        assert_eq!(e.layers.full_attention, 8);
        assert_eq!(e.layers.window, Some(1024));

        // Full layers here have 1 KV head of 512 (K) + 512 (V).
        let full = 8 * 32768 * (512 + 512) * 2;
        // Sliding layers: 8 heads of 256, window 1024 + batch 1024.
        let sliding = 40 * 2048 * 8 * (256 + 256) * 2;
        assert_eq!(e.kv_cache, full + sliding);
    }

    #[test]
    fn qwen35_has_recurrent_layers_and_skips_the_mtp_block() {
        let info = fixture("qwen35");
        let e = estimate(&info, 0, settings(32768)).unwrap();
        assert_eq!(e.layers.full_attention, 8);
        assert_eq!(e.layers.recurrent, 24);
        // 4 KV heads × 256 for K and V, f16.
        assert_eq!(e.kv_cache, 8 * 32768 * 4 * (256 + 256) * 2);
        // conv (4-1)×(4096 + 2×16×128) + state 128×4096, f32, per layer.
        assert_eq!(e.recurrent_state, 24 * 4 * (3 * 8192 + 128 * 4096));
        // Recurrent state does not grow with context.
        assert_eq!(
            estimate(&info, 0, settings(4096)).unwrap().recurrent_state,
            e.recurrent_state
        );
    }

    #[test]
    fn refuses_what_it_cannot_model() {
        let mut info = fixture("gemma4");
        info.remove("gemma4.block_count");
        assert_eq!(
            estimate(&info, 0, settings(4096)).unwrap_err(),
            EstimateError::Missing("gemma4.block_count".into())
        );

        let unknown_swa: Map<String, Value> = serde_json::from_value(serde_json::json!({
            "general.architecture": "newmodel",
            "newmodel.block_count": 4,
            "newmodel.context_length": 8192,
            "newmodel.attention.head_count": 8,
            "newmodel.attention.key_length": 64,
            "newmodel.attention.sliding_window": 512,
        }))
        .unwrap();
        assert_eq!(
            estimate(&unknown_swa, 0, settings(4096)).unwrap_err(),
            EstimateError::Missing("newmodel.attention.sliding_window_pattern".into())
        );

        let mut mla = unknown_swa.clone();
        mla.remove("newmodel.attention.sliding_window");
        mla.insert("newmodel.attention.kv_lora_rank".into(), 512.into());
        assert!(matches!(
            estimate(&mla, 0, settings(4096)),
            Err(EstimateError::Unsupported(_))
        ));
    }

    #[test]
    fn known_architectures_get_llama_cpps_default_pattern() {
        let info: Map<String, Value> = serde_json::from_value(serde_json::json!({
            "general.architecture": "gemma3",
            "gemma3.block_count": 12,
            "gemma3.context_length": 131072,
            "gemma3.attention.head_count": 8,
            "gemma3.attention.head_count_kv": 4,
            "gemma3.attention.key_length": 256,
            "gemma3.attention.sliding_window": 1024,
        }))
        .unwrap();
        let e = estimate(&info, 0, settings(8192)).unwrap();
        assert_eq!((e.layers.sliding_window, e.layers.full_attention), (10, 2));
    }

    #[test]
    fn fit_keeps_headroom() {
        assert_eq!(fit(10 * GIB, 12 * GIB, 16 * GIB), Fit::Gpu);
        assert_eq!(fit(11 * GIB + 1, 12 * GIB, 16 * GIB), Fit::Spills(1));
        assert_eq!(fit(40 * GIB, 12 * GIB, 16 * GIB), Fit::DoesNotFit);
    }
}
